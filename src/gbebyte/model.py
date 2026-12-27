"""Modele GbeByteSLM unifie supportant les 5 variantes d'ablation (M0 a M3B)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import tempfile
from typing import Any
import zipfile

import torch
import torch.nn as nn
import torch.nn.functional as F

from gbebyte.embedding import CausalConvSwiGLUBlock, FaByteEmbedding, FlatByteEmbedding
from gbebyte.patching import (
    DeterministicKpoliPatcher,
    LearnedHNetKpoliPatcher,
    LightweightGatedPooler,
    NaiveSpacePatcher,
    PatchCrossAttentionPooler,
    PatchCrossAttentionUnpooler,
    PositionModulatedDechunk,
    dechunk_patches,
    pool_and_shift_patches,
)
from gbebyte.transformer import CausalTransformerBackbone, LocalWindowTransformerBlock, RMSNorm


VALID_ARCH_TYPES = (
    "bpe",
    "byte_naive",
    "byte_patch_flat",
    "fabyte_det",
    "fabyte_learned",
)

VALID_POOLING_MODES = ("mean", "gated", "cross_attn")


@dataclass
class GbeByteConfig:
    """Configuration unifiee pour les 5 variantes de l'ablation GbeByte."""

    arch_type: str = "fabyte_det"
    vocab_size: int = 256
    d_model: int = 384
    n_layers: int = 6
    n_heads: int = 6
    d_ff: int = 1024
    local_d_ff: int | None = None
    dropout: float = 0.0
    max_seq_len: int = 2048
    max_patch_len: int = 8
    target_ratio: float = 4.0
    local_window_size: int = 32
    boundary_dropout: float = 0.15
    pooling_mode: str = "mean"
    unpool_k: int = 4
    max_intra_pos: int = 32
    grad_checkpoint: bool = False
    use_conv: bool = True
    tie_weights: bool = True

    def __post_init__(self) -> None:
        if self.arch_type not in VALID_ARCH_TYPES:
            raise ValueError(f"arch_type inconnu '{self.arch_type}'. Valides : {VALID_ARCH_TYPES}")
        if self.pooling_mode not in VALID_POOLING_MODES:
            raise ValueError(f"pooling_mode inconnu '{self.pooling_mode}'. Valides : {VALID_POOLING_MODES}")
        if self.unpool_k < 1:
            raise ValueError(f"unpool_k doit etre >= 1, recu {self.unpool_k}")
        if self.max_intra_pos < 1:
            raise ValueError(f"max_intra_pos doit etre >= 1, recu {self.max_intra_pos}")
        if self.arch_type != "bpe" and self.vocab_size != 256:
            self.vocab_size = 256
        if self.local_d_ff is None:
            self.local_d_ff = self.d_model * 2


class GbeByteSLM(nn.Module):
    """Petit modele de langage causal sans tokeniseur (ou baseline BPE pour M0)."""

    def __init__(self, config: GbeByteConfig) -> None:
        super().__init__()
        self.config = config
        d = config.d_model
        local_ff = config.local_d_ff if config.local_d_ff is not None else d * 2

        if config.arch_type == "bpe":
            self.token_emb: nn.Embedding | None = nn.Embedding(config.vocab_size, d)
            nn.init.normal_(self.token_emb.weight, mean=0.0, std=0.02)
            self.byte_emb: FlatByteEmbedding | FaByteEmbedding | None = None
        elif config.arch_type in ("byte_naive", "byte_patch_flat"):
            self.token_emb = None
            self.byte_emb = FlatByteEmbedding(d)
        else:
            self.token_emb = None
            self.byte_emb = FaByteEmbedding(d, use_conv=config.use_conv)

        self.is_hierarchical = config.arch_type in ("byte_patch_flat", "fabyte_det", "fabyte_learned")

        if self.is_hierarchical:
            self.local_encoder = nn.ModuleList(
                [
                    CausalConvSwiGLUBlock(d, kernel_size=4, dilation=1, d_ff=local_ff, dropout=config.dropout),
                    CausalConvSwiGLUBlock(d, kernel_size=4, dilation=2, d_ff=local_ff, dropout=config.dropout),
                ]
            )
            if config.arch_type == "byte_patch_flat":
                self.patcher: nn.Module = NaiveSpacePatcher(
                    max_patch_len=config.max_patch_len,
                    boundary_dropout=config.boundary_dropout,
                )
            elif config.arch_type == "fabyte_det":
                self.patcher = DeterministicKpoliPatcher(
                    max_patch_len=config.max_patch_len,
                    boundary_dropout=config.boundary_dropout,
                )
            else:
                self.patcher = LearnedHNetKpoliPatcher(d_model=d, target_ratio=config.target_ratio)

            self.bos_patch = nn.Parameter(torch.zeros(1, 1, d))
            nn.init.normal_(self.bos_patch, mean=0.0, std=0.02)
            self.gated_pooler: LightweightGatedPooler | None = None
            self.gated_dechunk: PositionModulatedDechunk | None = None
            self.patch_pooler: PatchCrossAttentionPooler | None = None
            self.patch_unpooler: PatchCrossAttentionUnpooler | None = None
            self.dec_proj: nn.Linear | None = None
            if config.pooling_mode == "gated":
                self.gated_pooler = LightweightGatedPooler(
                    d,
                    config.n_heads,
                    max_intra_pos=config.max_intra_pos,
                )
                self.gated_dechunk = PositionModulatedDechunk(
                    d,
                    max_intra_pos=config.max_intra_pos,
                )
            elif config.pooling_mode == "cross_attn":
                self.patch_pooler = PatchCrossAttentionPooler(
                    d,
                    config.n_heads,
                    max_intra_pos=config.max_intra_pos,
                    dropout=config.dropout,
                )
                self.patch_unpooler = PatchCrossAttentionUnpooler(
                    d,
                    config.n_heads,
                    unpool_k=config.unpool_k,
                    max_intra_pos=config.max_intra_pos,
                    dropout=config.dropout,
                )
            else:
                self.dec_proj = nn.Linear(d, d, bias=False)
            self.local_decoder = nn.ModuleList(
                [
                    CausalConvSwiGLUBlock(d, kernel_size=4, dilation=1, d_ff=local_ff, dropout=config.dropout),
                    LocalWindowTransformerBlock(
                        d,
                        config.n_heads,
                        local_ff,
                        window_size=config.local_window_size,
                        dropout=config.dropout,
                        max_seq_len=config.max_seq_len,
                    ),
                ]
            )
            self.norm_final = RMSNorm(d)

        self.backbone = CausalTransformerBackbone(
            n_layers=config.n_layers,
            d_model=d,
            n_heads=config.n_heads,
            d_ff=config.d_ff,
            dropout=config.dropout,
            max_seq_len=config.max_seq_len,
            grad_checkpoint=config.grad_checkpoint,
        )

        if not config.tie_weights:
            self.lm_head: nn.Linear | None = nn.Linear(d, config.vocab_size, bias=False)
        else:
            self.lm_head = None

    def embed_input_tokens(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Retourne les embeddings continus (B, L, d) avant toute convolution/attention."""
        if self.token_emb is not None:
            return self.token_emb(input_ids)
        assert self.byte_emb is not None
        return self.byte_emb.embed_tokens(input_ids)

    def _project_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        if self.lm_head is not None:
            return self.lm_head(hidden)
        if self.token_emb is not None:
            return F.linear(hidden, self.token_emb.weight)
        assert self.byte_emb is not None
        return F.linear(hidden, self.byte_emb.weight)

    def forward_from_embeddings(
        self, input_ids: torch.Tensor, e_in: torch.Tensor
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Passe avant complete depuis des embeddings d'entree e_in (pratique pour tester la causalite)."""
        if not self.is_hierarchical:
            h_out = self.backbone(e_in)
            logits = self._project_logits(h_out)
            zero = e_in.sum() * 0.0
            aux: dict[str, Any] = {
                "ratio_loss": zero,
                "compression_ratio": torch.tensor(1.0, device=e_in.device),
                "boundary_rate": torch.tensor(1.0, device=e_in.device),
            }
            return logits, aux

        assert self.byte_emb is not None
        h = self.byte_emb.apply_local_conv(e_in)
        for blk in self.local_encoder:
            h = blk(h)

        start_mask, ste_scale, ratio_loss, comp_ratio = self.patcher(input_ids, h)
        if self.gated_pooler is not None and self.gated_dechunk is not None:
            latent_in, patch_id, mask_bool, intra_pos = self.gated_pooler(h, start_mask, self.bos_patch)
            latent_out = self.backbone(latent_in)
            h_dec = h + self.gated_dechunk(latent_out, patch_id, intra_pos, ste_scale=ste_scale)
        elif self.patch_pooler is not None and self.patch_unpooler is not None:
            latent_in, patch_id, mask_bool, intra_pos = self.patch_pooler(h, start_mask, self.bos_patch)
            latent_out = self.backbone(latent_in)
            unpooled = self.patch_unpooler(h, latent_out, patch_id, intra_pos, ste_scale=ste_scale)
            h_dec = h + unpooled
        else:
            assert self.dec_proj is not None
            latent_in, patch_id, mask_bool = pool_and_shift_patches(h, start_mask, self.bos_patch)
            latent_out = self.backbone(latent_in)
            dechunked = dechunk_patches(latent_out, patch_id, ste_scale=ste_scale)
            h_dec = h + self.dec_proj(dechunked)

        for blk in self.local_decoder:
            h_dec = blk(h_dec)
        h_dec = self.norm_final(h_dec)

        logits = self._project_logits(h_dec)
        aux = {
            "ratio_loss": ratio_loss,
            "compression_ratio": comp_ratio,
            "boundary_rate": 1.0 / comp_ratio.clamp(min=1.0),
            "start_mask": mask_bool,
        }
        return logits, aux

    def forward(
        self, input_ids: torch.Tensor, return_aux: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, Any]]:
        e_in = self.embed_input_tokens(input_ids)
        logits, aux = self.forward_from_embeddings(input_ids, e_in)
        if return_aux:
            return logits, aux
        return logits

    def count_parameters(self) -> dict[str, int]:
        """Retourne le decompte total des parametres et hors table d'embedding."""
        total = sum(p.numel() for p in self.parameters())
        if self.token_emb is not None:
            emb = sum(p.numel() for p in self.token_emb.parameters())
        elif self.byte_emb is not None:
            emb = sum(p.numel() for p in self.byte_emb.parameters())
        else:
            emb = 0
        return {
            "total_params": int(total),
            "embedding_params": int(emb),
            "non_emb_params": int(total - emb),
        }

    @staticmethod
    def _sample_next_token(next_logits: torch.Tensor, temperature: float, top_k: int) -> torch.Tensor:
        logits_f = next_logits.float()
        if temperature <= 0.0:
            return torch.argmax(logits_f, dim=-1, keepdim=True)
        scaled = logits_f / float(temperature)
        if top_k > 0 and top_k < scaled.size(-1):
            vals, _ = torch.topk(scaled, top_k, dim=-1)
            cutoff = vals[:, -1].unsqueeze(-1)
            scaled = scaled.masked_fill(scaled < cutoff, float("-inf"))
        probs = F.softmax(scaled, dim=-1)
        return torch.multinomial(probs, num_samples=1)

    def _resolve_output_weight(self) -> torch.Tensor:
        if self.lm_head is not None:
            return self.lm_head.weight
        if self.token_emb is not None:
            return self.token_emb.weight
        assert self.byte_emb is not None
        return self.byte_emb.weight

    def _patcher_step(
        self,
        next_id: torch.Tensor,
        h_t: torch.Tensor,
        prev_byte: torch.Tensor,
        prev_h: torch.Tensor,
        run_len: int,
    ) -> tuple[bool, torch.Tensor | None]:
        """Determine en O(1) si next_id ouvre un nouveau patch en mode eval()."""
        arch = self.config.arch_type
        if arch == "byte_patch_flat":
            cand = bool((prev_byte[0, 0] == 32).item())
            return cand or (run_len >= self.patcher.max_patch_len), None
        if arch == "fabyte_det":
            cand = bool(self.patcher.is_sep_lut[prev_byte[0, 0]].item())
            can_split = not bool(self.patcher.is_non_splittable_lut[next_id[0, 0]].item())
            return (cand or (run_len >= self.patcher.max_patch_len)) and can_split, None

        # LearnedHNetKpoliPatcher
        q = F.normalize(self.patcher.w_q(h_t).float(), dim=-1, eps=1e-6)
        k_prev = F.normalize(self.patcher.w_k(prev_h).float(), dim=-1, eps=1e-6)
        cos_sim = (q * k_prev).sum(dim=-1)
        logits = self.patcher.logit_scale * (1.0 - cos_sim) + self.patcher.logit_bias
        p_t = torch.sigmoid(logits)
        allowed_t = (~self.patcher.is_non_splittable_lut[next_id]).to(torch.bool)
        p_guarded = p_t * allowed_t.to(p_t.dtype)
        is_start_t = (p_guarded >= 0.5) & allowed_t
        conf = torch.where(is_start_t, p_guarded, 1.0 - p_guarded)
        ste_scale = (conf + (1.0 - conf).detach()).to(h_t.dtype)
        return bool(is_start_t[0, 0].item()), ste_scale

    def _generate_non_hierarchical_cached(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int,
        temperature: float,
        top_k: int,
    ) -> torch.Tensor:
        if self.token_emb is not None:
            in_weight = self.token_emb.weight
        else:
            assert self.byte_emb is not None
            in_weight = self.byte_emb.weight
        out_weight = in_weight if self.lm_head is None else self.lm_head.weight

        e_in = F.embedding(prompt_ids, in_weight)
        h_out, backbone_kv = self.backbone(e_in, kv_cache=None, use_cache=True)
        next_id = self._sample_next_token(F.linear(h_out[:, -1, :], out_weight), temperature, top_k)
        generated = [prompt_ids, next_id]

        for _ in range(max_new_tokens - 1):
            e_t = F.embedding(next_id, in_weight)
            h_t, backbone_kv = self.backbone(e_t, kv_cache=backbone_kv, use_cache=True)
            next_id = self._sample_next_token(F.linear(h_t[:, -1, :], out_weight), temperature, top_k)
            generated.append(next_id)
        return torch.cat(generated, dim=1)

    def _generate_hierarchical_cached(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int,
        temperature: float,
        top_k: int,
    ) -> torch.Tensor:
        assert self.byte_emb is not None
        byte_weight = self.byte_emb.weight
        out_weight = byte_weight if self.lm_head is None else self.lm_head.weight

        e_in = F.embedding(prompt_ids, byte_weight)
        h, emb_conv_state = self.byte_emb.apply_local_conv_with_state(e_in, None)
        enc_conv_states: list[torch.Tensor] = []
        for blk in self.local_encoder:
            assert isinstance(blk, CausalConvSwiGLUBlock)
            h, st = blk.forward_with_state(h, None)
            enc_conv_states.append(st)

        start_mask, ste_scale, _, _ = self.patcher(prompt_ids, h)
        if self.gated_pooler is not None and self.gated_dechunk is not None:
            latent_in, patch_id, mask_bool, intra_pos = self.gated_pooler(h, start_mask, self.bos_patch)
            latent_out, backbone_kv = self.backbone(latent_in, kv_cache=None, use_cache=True)
            h_dec = h + self.gated_dechunk(latent_out, patch_id, intra_pos, ste_scale=ste_scale)
        else:
            assert self.dec_proj is not None
            latent_in, patch_id, mask_bool = pool_and_shift_patches(h, start_mask, self.bos_patch)
            latent_out, backbone_kv = self.backbone(latent_in, kv_cache=None, use_cache=True)
            dechunked = dechunk_patches(latent_out, patch_id, ste_scale=ste_scale)
            h_dec = h + self.dec_proj(dechunked)

        dec_conv_states: list[torch.Tensor | None] = []
        dec_win_kvs: list[tuple[torch.Tensor, torch.Tensor] | None] = []
        for blk in self.local_decoder:
            if isinstance(blk, CausalConvSwiGLUBlock):
                h_dec, st = blk.forward_with_state(h_dec, None)
                dec_conv_states.append(st)
                dec_win_kvs.append(None)
            else:
                h_dec, kv = blk(h_dec, kv_cache=None, use_cache=True)
                dec_conv_states.append(None)
                dec_win_kvs.append(kv)

        h_dec = self.norm_final(h_dec)
        next_id = self._sample_next_token(F.linear(h_dec[:, -1, :], out_weight), temperature, top_k)
        generated = [prompt_ids, next_id]

        last_start_idx = int(torch.nonzero(mask_bool[0], as_tuple=False)[-1].item())
        cur_patch_h = h[:, last_start_idx:, :]
        run_len = int(prompt_ids.size(1) - last_start_idx)
        prev_byte = prompt_ids[:, -1:]
        prev_h = h[:, -1:, :]
        last_latent_out = latent_out[:, -1:, :]

        for _ in range(max_new_tokens - 1):
            e_t = F.embedding(next_id, byte_weight)
            h_t, emb_conv_state = self.byte_emb.apply_local_conv_with_state(e_t, emb_conv_state)
            for idx, blk in enumerate(self.local_encoder):
                assert isinstance(blk, CausalConvSwiGLUBlock)
                h_t, enc_conv_states[idx] = blk.forward_with_state(h_t, enc_conv_states[idx])

            is_start, ste_scale_t = self._patcher_step(next_id, h_t, prev_byte, prev_h, run_len)
            if is_start:
                if self.gated_pooler is not None:
                    closed_patch = self.gated_pooler.pool_single_patch(cur_patch_h)
                else:
                    closed_patch = cur_patch_h.mean(dim=1, keepdim=True)
                last_latent_out, backbone_kv = self.backbone(closed_patch, kv_cache=backbone_kv, use_cache=True)
                cur_patch_h = h_t
                run_len = 1
                intra_pos_t = 0
            else:
                cur_patch_h = torch.cat([cur_patch_h, h_t], dim=1)
                intra_pos_t = min(run_len, self.config.max_intra_pos - 1)
                run_len += 1

            if self.gated_dechunk is not None:
                h_dec_t = h_t + self.gated_dechunk.dechunk_single_step(
                    last_latent_out, intra_pos_t, ste_scale=ste_scale_t
                )
            else:
                assert self.dec_proj is not None
                dechunk_in = (
                    last_latent_out
                    if ste_scale_t is None
                    else last_latent_out * ste_scale_t.view(1, 1, 1).to(last_latent_out.dtype)
                )
                h_dec_t = h_t + self.dec_proj(dechunk_in)

            for idx, blk in enumerate(self.local_decoder):
                if isinstance(blk, CausalConvSwiGLUBlock):
                    h_dec_t, dec_conv_states[idx] = blk.forward_with_state(h_dec_t, dec_conv_states[idx])
                else:
                    h_dec_t, dec_win_kvs[idx] = blk(h_dec_t, kv_cache=dec_win_kvs[idx], use_cache=True)

            h_dec_t = self.norm_final(h_dec_t)
            prev_byte = next_id
            prev_h = h_t
            next_id = self._sample_next_token(F.linear(h_dec_t[:, -1, :], out_weight), temperature, top_k)
            generated.append(next_id)

        return torch.cat(generated, dim=1)

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int = 64,
        temperature: float = 0.8,
        top_k: int = 40,
        use_cache: bool = True,
    ) -> torch.Tensor:
        """Generation autoregressive causalement alignee (avec KV-cache hierarchique exact)."""
        was_training = self.training
        self.eval()
        if max_new_tokens <= 0:
            out = prompt_ids.clone()
        elif (
            use_cache
            and prompt_ids.size(1) >= 1
            and (prompt_ids.size(1) + max_new_tokens) <= self.config.max_seq_len
        ):
            if not self.is_hierarchical:
                out = self._generate_non_hierarchical_cached(prompt_ids, max_new_tokens, temperature, top_k)
            elif prompt_ids.size(0) == 1 and self.config.pooling_mode in ("mean", "gated"):
                out = self._generate_hierarchical_cached(prompt_ids, max_new_tokens, temperature, top_k)
            else:
                out = self._generate_uncached(prompt_ids, max_new_tokens, temperature, top_k)
        else:
            out = self._generate_uncached(prompt_ids, max_new_tokens, temperature, top_k)

        if was_training:
            self.train()
        return out

    def _generate_uncached(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int,
        temperature: float,
        top_k: int,
    ) -> torch.Tensor:
        out = prompt_ids.clone()
        for _ in range(max_new_tokens):
            ctx = out[:, -self.config.max_seq_len :]
            logits = self(ctx)
            next_id = self._sample_next_token(logits[:, -1, :], temperature, top_k)
            out = torch.cat([out, next_id], dim=1)
        return out

    def save_checkpoint(
        self,
        path: str | Path,
        dtype: torch.dtype = torch.float16,
        metadata: dict[str, Any] | None = None,
    ) -> Path:
        """Exporte un checkpoint portable (FP16 par defaut) avec config et metadonnees."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        state = {
            k: (v.detach().cpu().to(dtype) if v.is_floating_point() else v.detach().cpu())
            for k, v in self.state_dict().items()
        }
        payload = {
            "version": "0.7.0",
            "config": asdict(self.config),
            "state_dict": state,
            "dtype": str(dtype).replace("torch.", ""),
            "param_counts": self.count_parameters(),
            "metadata": metadata or {},
        }
        torch.save(payload, out_path)
        return out_path

    @classmethod
    def from_checkpoint(
        cls,
        path: str | Path,
        map_location: str | torch.device = "cpu",
    ) -> tuple["GbeByteSLM", dict[str, Any]]:
        """Recharge un modele GbeByteSLM depuis un .pt/.zip ou un dossier PyTorch dezippe."""
        p = Path(path)
        if p.is_dir() or (p.is_file() and p.name == "data.pkl"):
            with tempfile.TemporaryDirectory() as td:
                repacked = repack_extracted_checkpoint(p, Path(td) / "repacked.pt")
                payload = torch.load(repacked, map_location="cpu", weights_only=False)
        else:
            payload = torch.load(p, map_location="cpu", weights_only=False)
        cfg = GbeByteConfig(**dict(payload["config"]))
        model = cls(cfg)
        state = {
            k: (v.float() if v.is_floating_point() else v)
            for k, v in payload["state_dict"].items()
        }
        model.load_state_dict(state, strict=True)
        model.to(map_location)
        model.eval()
        return model, payload


def repack_extracted_checkpoint(dir_or_pkl: str | Path, out_path: str | Path) -> Path:
    """Re-empaquete un dossier PyTorch dezippe (contenant data.pkl) en archive ZIP_STORED."""
    p = Path(dir_or_pkl)
    if p.is_file() and p.name == "data.pkl":
        pkl_dir = p.parent
    elif p.is_dir():
        if (p / "data.pkl").is_file():
            pkl_dir = p
        else:
            matches = sorted(p.rglob("data.pkl"))
            if not matches:
                raise FileNotFoundError(f"Aucun fichier data.pkl trouve dans : {p}")
            pkl_dir = matches[0].parent
    else:
        raise FileNotFoundError(f"Dossier checkpoint ou data.pkl introuvable : {p}")

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_STORED) as zf:
        for item in sorted(pkl_dir.rglob("*")):
            if item.is_file():
                arcname = f"{pkl_dir.name}/{item.relative_to(pkl_dir).as_posix()}"
                zf.write(item, arcname=arcname)
    return out


def build_ablation_config(
    arch_type: str,
    vocab_size: int = 8192,
    d_model: int = 384,
    n_layers: int = 6,
    n_heads: int = 6,
    d_ff: int = 1024,
    max_seq_len: int = 2048,
    local_window_size: int = 32,
    boundary_dropout: float = 0.15,
    pooling_mode: str = "mean",
    unpool_k: int = 4,
    grad_checkpoint: bool = False,
    iso_params: bool = True,
) -> GbeByteConfig:
    """Construit une configuration iso-parametres (Option A) pour chaque variante."""
    eff_layers = int(n_layers)
    local_ff = None
    if iso_params:
        if arch_type == "byte_naive":
            eff_layers = int(n_layers) + 2
        elif arch_type in ("byte_patch_flat", "fabyte_det", "fabyte_learned"):
            # Option A : compense les blocs locaux sans depasser M0_BPE ni M1_Naive
            if pooling_mode == "cross_attn":
                local_ff = max(32, ((int(d_model * 5 // 12) + 15) // 32) * 32)
            else:
                local_ff = int(d_model)

    return GbeByteConfig(
        arch_type=arch_type,
        vocab_size=vocab_size if arch_type == "bpe" else 256,
        d_model=d_model,
        n_layers=eff_layers,
        n_heads=n_heads,
        d_ff=d_ff,
        local_d_ff=local_ff,
        max_seq_len=max_seq_len,
        max_patch_len=8,
        target_ratio=4.0,
        local_window_size=local_window_size,
        boundary_dropout=boundary_dropout,
        pooling_mode=pooling_mode,
        unpool_k=unpool_k,
        grad_checkpoint=grad_checkpoint,
    )
