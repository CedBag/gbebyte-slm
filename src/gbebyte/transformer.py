"""Blocs Transformer causaux modernes (RMSNorm, RoPE, SwiGLU, Attention causale SDPA)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


class RMSNorm(nn.Module):
    """Normalisation RMS stable en precision mixte (calcul en float32)."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        x_f = x.float()
        normed = x_f * torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (normed * self.weight.float()).to(orig_dtype)


class SwiGLU(nn.Module):
    """Reseau feed-forward a porte SiLU (SwiGLU) sans biais."""

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.w1 = nn.Linear(d_model, d_ff, bias=False)
        self.w3 = nn.Linear(d_model, d_ff, bias=False)
        self.w2 = nn.Linear(d_ff, d_model, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.w2(F.silu(self.w1(x)) * self.w3(x)))


class RotaryEmbedding(nn.Module):
    """Encodage positionnel rotatif (RoPE) avec mise en cache dynamique."""

    inv_freq: torch.Tensor
    cos_cached: torch.Tensor
    sin_cached: torch.Tensor

    def __init__(self, head_dim: int, max_seq_len: int = 2048, base: float = 10000.0) -> None:
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError(f"head_dim doit etre pair pour RoPE, recu {head_dim}")
        self.head_dim = int(head_dim)
        self.base = float(base)
        inv_freq = 1.0 / (self.base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.register_buffer("cos_cached", torch.empty(0), persistent=False)
        self.register_buffer("sin_cached", torch.empty(0), persistent=False)
        self._build_cache(max_seq_len, device=inv_freq.device)

    def _build_cache(self, seq_len: int, device: torch.device) -> None:
        t = torch.arange(seq_len, device=device, dtype=torch.float32)
        freqs = torch.outer(t, self.inv_freq.to(device))
        emb = torch.cat([freqs, freqs], dim=-1)
        self.cos_cached = emb.cos().unsqueeze(0).unsqueeze(0)  # (1, 1, L, head_dim)
        self.sin_cached = emb.sin().unsqueeze(0).unsqueeze(0)

    def get_cos_sin(
        self,
        seq_len: int,
        device: torch.device,
        dtype: torch.dtype,
        offset: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        need_len = int(offset) + int(seq_len)
        if self.cos_cached.numel() == 0 or self.cos_cached.size(2) < need_len or self.cos_cached.device != device:
            self._build_cache(max(need_len, 256), device=device)
        return (
            self.cos_cached[:, :, int(offset) : need_len, :].to(dtype),
            self.sin_cached[:, :, int(offset) : need_len, :].to(dtype),
        )


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.size(-1) // 2
    return torch.cat([-x[..., half:], x[..., :half]], dim=-1)


def apply_rotary_emb(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Applique la rotation RoPE aux tenseurs Q et K de forme (B, n_heads, L, head_dim)."""
    return (q * cos) + (_rotate_half(q) * sin), (k * cos) + (_rotate_half(k) * sin)


class CausalSelfAttention(nn.Module):
    """Attention multi-tetes strictement causale avec RoPE et SDPA (globale ou fenetre locale)."""

    _window_mask_cached: torch.Tensor

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        dropout: float = 0.0,
        max_seq_len: int = 2048,
        window_size: int | None = None,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) doit etre divisible par n_heads ({n_heads})")
        if window_size is not None and window_size < 1:
            raise ValueError(f"window_size doit etre >= 1, recu {window_size}")
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.head_dim = d_model // n_heads
        self.dropout = float(dropout)
        self.window_size = int(window_size) if window_size is not None else None

        self.qkv_proj = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.resid_drop = nn.Dropout(dropout)
        self.rope = RotaryEmbedding(self.head_dim, max_seq_len=max_seq_len)
        self.register_buffer("_window_mask_cached", torch.empty(0, dtype=torch.bool), persistent=False)

    def _get_window_mask(self, seq_len: int, device: torch.device) -> torch.Tensor:
        assert self.window_size is not None
        if (
            self._window_mask_cached.numel() == 0
            or self._window_mask_cached.size(0) < seq_len
            or self._window_mask_cached.device != device
        ):
            size = max(seq_len, 256)
            pos = torch.arange(size, device=device)
            diff = pos.unsqueeze(1) - pos.unsqueeze(0)
            self._window_mask_cached = (diff >= 0) & (diff < self.window_size)
        return self._window_mask_cached[:seq_len, :seq_len]

    def forward(
        self,
        x: torch.Tensor,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        bsz, seq_len, _ = x.shape
        qkv = self.qkv_proj(x).view(bsz, seq_len, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)  # (B, H, L, Dh)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        past_len = 0 if kv_cache is None else int(kv_cache[0].size(2))
        cos, sin = self.rope.get_cos_sin(seq_len, device=x.device, dtype=q.dtype, offset=past_len)
        q, k = apply_rotary_emb(q, k, cos, sin)

        attn_drop = self.dropout if self.training else 0.0
        if kv_cache is None and not use_cache:
            if self.window_size is None:
                out = F.scaled_dot_product_attention(q, k, v, dropout_p=attn_drop, is_causal=True)
            else:
                mask = self._get_window_mask(seq_len, x.device)
                out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=attn_drop, is_causal=False)
            out = out.transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)
            return self.resid_drop(self.out_proj(out))

        k_full = torch.cat([kv_cache[0], k], dim=2) if kv_cache is not None else k
        v_full = torch.cat([kv_cache[1], v], dim=2) if kv_cache is not None else v
        total_len = past_len + seq_len

        if self.window_size is None:
            if past_len == 0:
                out = F.scaled_dot_product_attention(q, k_full, v_full, dropout_p=attn_drop, is_causal=True)
            elif seq_len == 1:
                out = F.scaled_dot_product_attention(q, k_full, v_full, dropout_p=attn_drop, is_causal=False)
            else:
                q_pos = torch.arange(past_len, total_len, device=x.device).unsqueeze(1)
                k_pos = torch.arange(total_len, device=x.device).unsqueeze(0)
                out = F.scaled_dot_product_attention(
                    q, k_full, v_full, attn_mask=(q_pos >= k_pos), dropout_p=attn_drop, is_causal=False
                )
        else:
            if past_len == 0:
                mask = self._get_window_mask(seq_len, x.device)
                out = F.scaled_dot_product_attention(
                    q, k_full, v_full, attn_mask=mask, dropout_p=attn_drop, is_causal=False
                )
            elif seq_len == 1:
                k_win = k_full[:, :, -self.window_size :, :]
                v_win = v_full[:, :, -self.window_size :, :]
                out = F.scaled_dot_product_attention(q, k_win, v_win, dropout_p=attn_drop, is_causal=False)
            else:
                q_pos = torch.arange(past_len, total_len, device=x.device).unsqueeze(1)
                k_pos = torch.arange(total_len, device=x.device).unsqueeze(0)
                diff = q_pos - k_pos
                mask = (diff >= 0) & (diff < self.window_size)
                out = F.scaled_dot_product_attention(
                    q, k_full, v_full, attn_mask=mask, dropout_p=attn_drop, is_causal=False
                )

        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)
        return self.resid_drop(self.out_proj(out)), (k_full, v_full)


class LocalWindowAttention(CausalSelfAttention):
    """Attention causale a fenetre glissante locale de taille W octets."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        window_size: int = 32,
        dropout: float = 0.0,
        max_seq_len: int = 2048,
    ) -> None:
        super().__init__(
            d_model=d_model,
            n_heads=n_heads,
            dropout=dropout,
            max_seq_len=max_seq_len,
            window_size=window_size,
        )


class TransformerBlock(nn.Module):
    """Bloc Pre-Norm Transformer (RMSNorm + CausalSelfAttention + SwiGLU)."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        dropout: float = 0.0,
        max_seq_len: int = 2048,
        window_size: int | None = None,
    ) -> None:
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.attn = CausalSelfAttention(
            d_model, n_heads, dropout=dropout, max_seq_len=max_seq_len, window_size=window_size
        )
        self.norm2 = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, d_ff, dropout=dropout)

    def forward(
        self,
        x: torch.Tensor,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        if kv_cache is None and not use_cache:
            x = x + self.attn(self.norm1(x))
            x = x + self.ffn(self.norm2(x))
            return x
        attn_out, new_kv = self.attn(self.norm1(x), kv_cache=kv_cache, use_cache=True)
        x = x + attn_out
        x = x + self.ffn(self.norm2(x))
        return x, new_kv


class LocalWindowTransformerBlock(TransformerBlock):
    """Bloc local causal a fenetre glissante (O(L * W)) pour decodeur d'octets."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        window_size: int = 32,
        dropout: float = 0.0,
        max_seq_len: int = 2048,
    ) -> None:
        super().__init__(
            d_model=d_model,
            n_heads=n_heads,
            d_ff=d_ff,
            dropout=dropout,
            max_seq_len=max_seq_len,
            window_size=window_size,
        )


class CausalTransformerBackbone(nn.Module):
    """Tronc Transformer causal pre-norme empile."""

    def __init__(
        self,
        n_layers: int,
        d_model: int,
        n_heads: int,
        d_ff: int,
        dropout: float = 0.0,
        max_seq_len: int = 2048,
        grad_checkpoint: bool = False,
    ) -> None:
        super().__init__()
        self.grad_checkpoint = bool(grad_checkpoint)
        self.blocks = nn.ModuleList(
            [
                TransformerBlock(d_model, n_heads, d_ff, dropout=dropout, max_seq_len=max_seq_len)
                for _ in range(n_layers)
            ]
        )
        self.norm_out = RMSNorm(d_model)

    def forward(
        self,
        x: torch.Tensor,
        kv_cache: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        use_cache: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]:
        if kv_cache is None and not use_cache:
            for block in self.blocks:
                if self.grad_checkpoint and self.training:
                    x = checkpoint(block, x, use_reentrant=False)
                else:
                    x = block(x)
            return self.norm_out(x)

        new_caches: list[tuple[torch.Tensor, torch.Tensor]] = []
        for idx, block in enumerate(self.blocks):
            layer_cache = None if kv_cache is None else kv_cache[idx]
            x, new_kv = block(x, kv_cache=layer_cache, use_cache=True)
            new_caches.append(new_kv)
        return self.norm_out(x), new_caches
