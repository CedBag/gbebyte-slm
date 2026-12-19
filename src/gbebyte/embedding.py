"""Couches d'embedding d'octets et blocs locaux causaux Conv1D O(L)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from gbebyte.transformer import RMSNorm, SwiGLU
from gbebyte.utf8_fa import BYTE_FA_VEC, BYTE_LEFT_VEC, BYTE_RIGHT_VEC


class CausalConvSwiGLUBlock(nn.Module):
    """Bloc local causal O(L) : Conv1D profondeur gauche-paddee + projection + SwiGLU."""

    def __init__(
        self,
        d_model: int,
        kernel_size: int = 4,
        dilation: int = 1,
        d_ff: int | None = None,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.kernel_size = int(kernel_size)
        self.dilation = int(dilation)
        self.left_pad = (self.kernel_size - 1) * self.dilation

        self.norm1 = RMSNorm(d_model)
        self.dw_conv = nn.Conv1d(
            d_model,
            d_model,
            kernel_size=self.kernel_size,
            dilation=self.dilation,
            groups=d_model,
            bias=False,
        )
        self.pw_proj = nn.Linear(d_model, d_model, bias=False)
        self.drop = nn.Dropout(dropout)
        self.norm2 = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, d_ff if d_ff is not None else d_model * 2, dropout=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x).transpose(1, 2)  # (B, D, L)
        if self.left_pad > 0:
            h = F.pad(h, (self.left_pad, 0))
        h = self.dw_conv(h).transpose(1, 2)  # (B, L, D)
        x = x + self.drop(self.pw_proj(h))
        x = x + self.drop(self.ffn(self.norm2(x)))
        return x

    def forward_with_state(
        self, x: torch.Tensor, conv_state: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Passe avant avec etat glissant O(1) par pas de generation."""
        normed = self.norm1(x).transpose(1, 2)  # (B, D, L)
        if self.left_pad > 0:
            if conv_state is None:
                padded = F.pad(normed, (self.left_pad, 0))
            else:
                padded = torch.cat([conv_state, normed], dim=2)
            new_state = padded[:, :, -self.left_pad :]
        else:
            padded = normed
            new_state = normed[:, :, :0]
        h = self.dw_conv(padded).transpose(1, 2)
        x = x + self.drop(self.pw_proj(h))
        x = x + self.drop(self.ffn(self.norm2(x)))
        return x, new_state


class FlatByteEmbedding(nn.Module):
    """Embedding plat standard sur 256 octets sans biais structurel Matrice-256."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.emb = nn.Embedding(256, d_model)
        nn.init.normal_(self.emb.weight, mean=0.0, std=0.02)

    @property
    def weight(self) -> torch.Tensor:
        return self.emb.weight

    def embed_tokens(self, x: torch.Tensor) -> torch.Tensor:
        return self.emb(x)

    def apply_local_conv(self, e: torch.Tensor) -> torch.Tensor:
        return e

    def apply_local_conv_with_state(
        self, e: torch.Tensor, conv_state: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        return e, None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(x)


class FaByteEmbedding(nn.Module):
    """Embedding plein rang ancre sur l'isomorphisme exact Octet UTF-8 <-> Du Matrice-256.

    e(b) = W_g k_g(i) + W_d k_d(j) + W_fa v_fa(b) + R[b]

    Le residu libre R[b] evite un goulot d'etranglement lineaire de rang 12,
    tandis que la Conv1D causale k=4 assemble localement les caracteres UTF-8 multi-octets.
    """

    left_vec: torch.Tensor
    right_vec: torch.Tensor
    fa_vec: torch.Tensor

    def __init__(self, d_model: int, use_conv: bool = True, residual_std: float = 0.02) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.use_conv = bool(use_conv)

        self.register_buffer("left_vec", torch.tensor(BYTE_LEFT_VEC, dtype=torch.float32))
        self.register_buffer("right_vec", torch.tensor(BYTE_RIGHT_VEC, dtype=torch.float32))
        self.register_buffer("fa_vec", torch.tensor(BYTE_FA_VEC, dtype=torch.float32))

        self.w_g = nn.Linear(4, d_model, bias=False)
        self.w_d = nn.Linear(4, d_model, bias=False)
        self.w_fa = nn.Linear(4, d_model, bias=False)
        self.residual = nn.Embedding(256, d_model)

        for proj in (self.w_g, self.w_d, self.w_fa):
            nn.init.normal_(proj.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.residual.weight, mean=0.0, std=float(residual_std))

        if self.use_conv:
            # Noyau causal largeur 4 pour couvrir 1 caractere UTF-8 complet (1..4 octets)
            self.conv_norm = RMSNorm(d_model)
            self.causal_conv = nn.Conv1d(
                d_model, d_model, kernel_size=4, groups=d_model, bias=False
            )
            self.conv_proj = nn.Linear(d_model, d_model, bias=False)
            nn.init.zeros_(self.conv_proj.weight)

    def build_embedding_table(self) -> torch.Tensor:
        """Assemble la matrice (256, d_model) combinee sur l'hypercube Fa et le residu."""
        dtype = self.residual.weight.dtype
        l_v = self.left_vec.to(dtype)
        r_v = self.right_vec.to(dtype)
        f_v = self.fa_vec.to(dtype)
        return self.w_g(l_v) + self.w_d(r_v) + self.w_fa(f_v) + self.residual.weight

    @property
    def weight(self) -> torch.Tensor:
        return self.build_embedding_table()

    def embed_tokens(self, x: torch.Tensor) -> torch.Tensor:
        return F.embedding(x, self.build_embedding_table())

    def apply_local_conv(self, e: torch.Tensor) -> torch.Tensor:
        if not self.use_conv:
            return e
        h = self.conv_norm(e).transpose(1, 2)
        h = F.pad(h, (3, 0))
        h = self.causal_conv(h).transpose(1, 2)
        return e + self.conv_proj(h)

    def apply_local_conv_with_state(
        self, e: torch.Tensor, conv_state: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if not self.use_conv:
            return e, None
        normed = self.conv_norm(e).transpose(1, 2)
        padded = F.pad(normed, (3, 0)) if conv_state is None else torch.cat([conv_state, normed], dim=2)
        new_state = padded[:, :, -3:]
        h = self.causal_conv(padded).transpose(1, 2)
        return e + self.conv_proj(h), new_state

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.apply_local_conv(self.embed_tokens(x))
