"""Modele GbeByteSLM unifie supportant les 5 variantes d'ablation (M0 a M3B)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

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

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int = 64,
        temperature: float = 0.8,
        top_k: int = 40,
    ) -> torch.Tensor:
        """Generation autorégressive causalement alignee sur max_seq_len."""
        was_training = self.training
        self.eval()
        out = prompt_ids.clone()
        for _ in range(max_new_tokens):
            ctx = out[:, -self.config.max_seq_len :]
            logits = self(ctx)
            next_logits = logits[:, -1, :].float()
            if temperature <= 0.0:
                next_id = torch.argmax(next_logits, dim=-1, keepdim=True)
            else:
                scaled = next_logits / float(temperature)
                if top_k > 0 and top_k < scaled.size(-1):
                    vals, _ = torch.topk(scaled, top_k, dim=-1)
                    cutoff = vals[:, -1].unsqueeze(-1)
                    scaled = scaled.masked_fill(scaled < cutoff, float("-inf"))
                probs = F.softmax(scaled, dim=-1)
                next_id = torch.multinomial(probs, num_samples=1)
            out = torch.cat([out, next_id], dim=1)
        if was_training:
            self.train()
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
            "version": "0.5.0",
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
        """Recharge un modele GbeByteSLM depuis un fichier .pt exporte."""
        payload = torch.load(Path(path), map_location="cpu", weights_only=False)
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
