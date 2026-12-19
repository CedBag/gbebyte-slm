"""Modules de regroupement dynamique d'octets (Patching) strictement causaux.

Contient :
- pool_and_shift_patches : agregation par moyenne + decalage causal strict P_{m-1}
- dechunk_patches : re-expansion O(L) avec support Straight-Through Estimator (STE)
- compute_intra_patch_positions : indices causaux intra-patch pour Cross-Attention BLT
- LightweightGatedPooler : agregation ponderee par groupe O(L) avec residu mean-pooling
- PositionModulatedDechunk : modulation FiLM causale par position intra-patch O(L)
- PatchCrossAttentionPooler : pooling multi-tetes O(L) intra-patch (encodeur octets -> patches)
- PatchCrossAttentionUnpooler : unpooling causal O(L * K_p) multi-patches (decodeur patches -> octets)
- NaiveSpacePatcher (baseline M2) : coupure sur espace sans garde-fou UTF-8
- DeterministicKpoliPatcher (Version A, M3A) : separateurs + garde-fou Kpoli gauche
- LearnedHNetKpoliPatcher (Version B, M3B) : routeur cosinus + Ratio Loss H-Net + garde-fou Kpoli
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from gbebyte.transformer import RMSNorm
from gbebyte.utf8_fa import BYTE_IS_CONTINUATION, BYTE_IS_NON_SPLITTABLE, BYTE_IS_SEPARATOR


def _apply_deterministic_max_len(
    cand_start: torch.Tensor, can_split: torch.Tensor | None, max_patch_len: int
) -> torch.Tensor:
    """Construit start_mask causal avec longueur maximale par patch.

    Execution vectorisee sur CPU (B,) sur L colonnes afin d'eviter L lancements
    de petits kernels CUDA par lot.
    """
    bsz, seq_len = cand_start.shape
    cand_np = cand_start.detach().cpu().numpy().astype(bool)
    split_np = (
        can_split.detach().cpu().numpy().astype(bool)
        if can_split is not None
        else np.ones((bsz, seq_len), dtype=bool)
    )
    out_np = np.zeros((bsz, seq_len), dtype=bool)
    out_np[:, 0] = True
    run_len = np.ones(bsz, dtype=np.int32)
    max_len = int(max_patch_len)

    for t in range(1, seq_len):
        trigger = (cand_np[:, t] | (run_len >= max_len)) & split_np[:, t]
        out_np[:, t] = trigger
        run_len = np.where(trigger, 1, run_len + 1)

    return torch.from_numpy(out_np).to(device=cand_start.device, dtype=torch.bool)


def pool_and_shift_patches(
    h_local: torch.Tensor, start_mask: torch.Tensor, bos_patch: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Regroupe h_local par patch et decale causalement d'un patch.

    Invariant anti-fuite : pour tout octet dans le patch m, le vecteur latent
    recupere apres attention latente ne peut dependre que de [bos_patch, P_0, ..., P_{m-1}],
    jamais des octets futurs du patch m courant.
    """
    bsz, seq_len, d_model = h_local.shape
    mask_bool = start_mask.to(torch.bool).clone()
    mask_bool[:, 0] = True

    patch_id = torch.cumsum(mask_bool.to(torch.long), dim=1) - 1
    m_max = int(patch_id.max().item()) + 1

    idx = patch_id.unsqueeze(-1).expand(-1, -1, d_model)
    sums = torch.zeros(bsz, m_max, d_model, device=h_local.device, dtype=h_local.dtype)
    sums.scatter_add_(1, idx, h_local)

    counts = torch.zeros(bsz, m_max, 1, device=h_local.device, dtype=h_local.dtype)
    ones = torch.ones(bsz, seq_len, 1, device=h_local.device, dtype=h_local.dtype)
    counts.scatter_add_(1, patch_id.unsqueeze(-1), ones)

    patches = sums / counts.clamp(min=1.0)
    bos = bos_patch.view(1, 1, d_model).to(device=patches.device, dtype=patches.dtype).expand(bsz, 1, d_model)
    if m_max > 1:
        latent_in = torch.cat([bos, patches[:, :-1, :]], dim=1)
    else:
        latent_in = bos
    return latent_in, patch_id, mask_bool


def dechunk_patches(
    latent_out: torch.Tensor, patch_id: torch.Tensor, ste_scale: torch.Tensor | None = None
) -> torch.Tensor:
    """Re-projette les etats latents P_{m-1} sur chaque octet du patch m."""
    idx = patch_id.unsqueeze(-1).expand(-1, -1, latent_out.size(-1))
    dechunked = torch.gather(latent_out, 1, idx)
    if ste_scale is not None:
        dechunked = dechunked * ste_scale.to(dtype=dechunked.dtype).unsqueeze(-1)
    return dechunked


def compute_intra_patch_positions(mask_bool: torch.Tensor, max_intra_pos: int = 32) -> torch.Tensor:
    """Calcule la position relative causale de chaque octet dans son patch courant."""
    bsz, seq_len = mask_bool.shape
    positions = torch.arange(seq_len, device=mask_bool.device, dtype=torch.long).unsqueeze(0).expand(bsz, -1)
    start_pos_per_byte = torch.where(mask_bool, positions, torch.zeros_like(positions)).cummax(dim=1).values
    return (positions - start_pos_per_byte).clamp(0, max(1, int(max_intra_pos)) - 1)


def _segmented_softmax_by_patch(
    scores: torch.Tensor, patch_id: torch.Tensor, m_max: int
) -> torch.Tensor:
    """Softmax numeriquement stable (float32) groupee par patch avec max detache."""
    bsz, _, n_groups = scores.shape
    idx_g = patch_id.unsqueeze(-1).expand(-1, -1, n_groups)
    max_s = torch.full((bsz, m_max, n_groups), -1e9, device=scores.device, dtype=torch.float32)
    max_s.scatter_reduce_(1, idx_g, scores.detach(), reduce="amax", include_self=True)
    exp_s = torch.exp(scores - torch.gather(max_s, 1, idx_g))
    sum_exp = torch.zeros((bsz, m_max, n_groups), device=scores.device, dtype=torch.float32)
    sum_exp.scatter_add_(1, idx_g, exp_s)
    return exp_s / torch.gather(sum_exp, 1, idx_g).clamp(min=1e-9)


def _compute_mean_patches(
    h_local: torch.Tensor, start_mask: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    bsz, seq_len, d_model = h_local.shape
    mask_bool = start_mask.to(torch.bool).clone()
    mask_bool[:, 0] = True
    patch_id = torch.cumsum(mask_bool.to(torch.long), dim=1) - 1
    m_max = int(patch_id.max().item()) + 1
    idx_d = patch_id.unsqueeze(-1).expand(-1, -1, d_model)
    sums = torch.zeros(bsz, m_max, d_model, device=h_local.device, dtype=h_local.dtype)
    sums.scatter_add_(1, idx_d, h_local)
    counts = torch.zeros(bsz, m_max, 1, device=h_local.device, dtype=h_local.dtype)
    ones = torch.ones(bsz, seq_len, 1, device=h_local.device, dtype=h_local.dtype)
    counts.scatter_add_(1, patch_id.unsqueeze(-1), ones)
    return sums / counts.clamp(min=1.0), patch_id, mask_bool, m_max


def _shift_patches_causal(patches: torch.Tensor, bos_patch: torch.Tensor) -> torch.Tensor:
    bsz, m_max, d_model = patches.shape
    bos = bos_patch.view(1, 1, d_model).to(device=patches.device, dtype=patches.dtype).expand(bsz, 1, d_model)
    if m_max > 1:
        return torch.cat([bos, patches[:, :-1, :]], dim=1)
    return bos


class LightweightGatedPooler(nn.Module):
    """Agregation legere par groupes O(L) conservant la stabilite du mean-pooling (~10k params)."""

    def __init__(self, d_model: int, n_groups: int, max_intra_pos: int = 32) -> None:
        super().__init__()
        if d_model % n_groups != 0:
            raise ValueError(f"d_model ({d_model}) doit etre divisible par n_groups ({n_groups})")
        if max_intra_pos < 1:
            raise ValueError(f"max_intra_pos doit etre >= 1, recu {max_intra_pos}")
        self.d_model = int(d_model)
        self.n_groups = int(n_groups)
        self.group_dim = d_model // n_groups
        self.max_intra_pos = int(max_intra_pos)

        self.norm = RMSNorm(d_model)
        self.gate_proj = nn.Linear(d_model, self.n_groups, bias=False)
        nn.init.normal_(self.gate_proj.weight, mean=0.0, std=0.02)
        self.intra_pos_bias = nn.Embedding(self.max_intra_pos, self.n_groups)
        nn.init.zeros_(self.intra_pos_bias.weight)
        self.mix_scale = nn.Parameter(torch.full((1, 1, d_model), 0.1))

    def forward(
        self, h_local: torch.Tensor, start_mask: torch.Tensor, bos_patch: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, seq_len, d_model = h_local.shape
        mean_patches, patch_id, mask_bool, m_max = _compute_mean_patches(h_local, start_mask)
        intra_pos = compute_intra_patch_positions(mask_bool, self.max_intra_pos)

        scores = self.gate_proj(self.norm(h_local)).float() + self.intra_pos_bias(intra_pos).float()
        attn_w = _segmented_softmax_by_patch(scores, patch_id, m_max).to(h_local.dtype)

        grouped_h = h_local.view(bsz, seq_len, self.n_groups, self.group_dim)
        weighted = (grouped_h * attn_w.unsqueeze(-1)).reshape(bsz, seq_len, d_model)
        idx_d = patch_id.unsqueeze(-1).expand(-1, -1, d_model)
        gated_patches = torch.zeros(bsz, m_max, d_model, device=h_local.device, dtype=h_local.dtype)
        gated_patches.scatter_add_(1, idx_d, weighted)

        patches = mean_patches + self.mix_scale.to(h_local.dtype) * (gated_patches - mean_patches)
        latent_in = _shift_patches_causal(patches, bos_patch)
        return latent_in, patch_id, mask_bool, intra_pos

    def pool_single_patch(self, h_patch: torch.Tensor) -> torch.Tensor:
        """Agrege un unique patch ferme (B, p_len, D) identiquement a forward()."""
        bsz, p_len, d_model = h_patch.shape
        mean_patch = h_patch.mean(dim=1, keepdim=True)
        intra_pos = torch.arange(p_len, device=h_patch.device, dtype=torch.long).clamp(0, self.max_intra_pos - 1)
        scores = self.gate_proj(self.norm(h_patch)).float() + self.intra_pos_bias(intra_pos).float().unsqueeze(0)
        attn_w = F.softmax(scores, dim=1).to(h_patch.dtype)
        grouped_h = h_patch.view(bsz, p_len, self.n_groups, self.group_dim)
        gated_patch = (grouped_h * attn_w.unsqueeze(-1)).sum(dim=1, keepdim=True).reshape(bsz, 1, d_model)
        return mean_patch + self.mix_scale.to(h_patch.dtype) * (gated_patch - mean_patch)


class PositionModulatedDechunk(nn.Module):
    """Dechunking O(L) a autoroute lineaire + modulation FiLM par position intra-patch."""

    def __init__(self, d_model: int, max_intra_pos: int = 32) -> None:
        super().__init__()
        if max_intra_pos < 1:
            raise ValueError(f"max_intra_pos doit etre >= 1, recu {max_intra_pos}")
        self.d_model = int(d_model)
        self.max_intra_pos = int(max_intra_pos)
        self.dec_proj = nn.Linear(d_model, d_model, bias=False)
        self.pos_scale = nn.Embedding(self.max_intra_pos, d_model)
        self.pos_shift = nn.Embedding(self.max_intra_pos, d_model)
        nn.init.zeros_(self.pos_scale.weight)
        nn.init.zeros_(self.pos_shift.weight)

    def forward(
        self,
        latent_out: torch.Tensor,
        patch_id: torch.Tensor,
        intra_pos: torch.Tensor,
        ste_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        dechunked = dechunk_patches(latent_out, patch_id, ste_scale=ste_scale)
        base = self.dec_proj(dechunked)
        scale = 1.0 + self.pos_scale(intra_pos).to(base.dtype)
        shift = self.pos_shift(intra_pos).to(base.dtype)
        if ste_scale is not None:
            shift = shift * ste_scale.to(base.dtype).unsqueeze(-1)
        return base * scale + shift

    def dechunk_single_step(
        self,
        latent_vec: torch.Tensor,
        intra_pos_idx: int,
        ste_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Dechunking O(1) pour un pas unique d'inference a la position intra-patch."""
        pos = min(max(0, int(intra_pos_idx)), self.max_intra_pos - 1)
        idx = torch.tensor([[pos]], device=latent_vec.device, dtype=torch.long)
        dechunked = latent_vec
        scale_t: torch.Tensor | None = None
        if ste_scale is not None:
            scale_t = ste_scale.reshape(latent_vec.size(0), 1, 1).to(dtype=latent_vec.dtype)
            dechunked = dechunked * scale_t
        base = self.dec_proj(dechunked)
        scale = 1.0 + self.pos_scale(idx).to(base.dtype)
        shift = self.pos_shift(idx).to(base.dtype)
        if scale_t is not None:
            shift = shift * scale_t.to(base.dtype)
        return base * scale + shift


class PatchCrossAttentionPooler(nn.Module):
    """Agregation causale Bytes -> Patches par Cross-Attention multi-tetes O(L * d).

    Chaque patch m utilise son etat moyen initial comme requete pour extraire
    de facon differentielle et ordonnee les representations d'octets de ce patch,
    avant decalage causal strict [bos_patch, P_0, ..., P_{M-2}].
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        max_intra_pos: int = 32,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) doit etre divisible par n_heads ({n_heads})")
        if max_intra_pos < 1:
            raise ValueError(f"max_intra_pos doit etre >= 1, recu {max_intra_pos}")
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.head_dim = d_model // n_heads
        self.max_intra_pos = int(max_intra_pos)
        self.scale = self.head_dim**-0.5

        self.norm_q = RMSNorm(d_model)
        self.norm_kv = RMSNorm(d_model)
        self.intra_pos_emb = nn.Embedding(self.max_intra_pos, d_model)
        nn.init.normal_(self.intra_pos_emb.weight, mean=0.0, std=0.02)

        self.w_q = nn.Linear(d_model, d_model, bias=False)
        self.w_kv = nn.Linear(d_model, 2 * d_model, bias=False)
        self.w_o = nn.Linear(d_model, d_model, bias=False)
        nn.init.normal_(self.w_o.weight, mean=0.0, std=0.02 / (2.0**0.5))
        self.resid_drop = nn.Dropout(dropout)

    def forward(
        self, h_local: torch.Tensor, start_mask: torch.Tensor, bos_patch: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, seq_len, d_model = h_local.shape
        mean_patches, patch_id, mask_bool, m_max = _compute_mean_patches(h_local, start_mask)
        intra_pos = compute_intra_patch_positions(mask_bool, self.max_intra_pos)

        q_patch = self.w_q(self.norm_q(mean_patches)).view(bsz, m_max, self.n_heads, self.head_dim)
        h_pos = self.norm_kv(h_local) + self.intra_pos_emb(intra_pos).to(h_local.dtype)
        k_byte, v_byte = self.w_kv(h_pos).chunk(2, dim=-1)
        k_byte = k_byte.view(bsz, seq_len, self.n_heads, self.head_dim)
        v_byte = v_byte.view(bsz, seq_len, self.n_heads, self.head_dim)

        idx_hd = patch_id.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, self.n_heads, self.head_dim)
        q_byte = torch.gather(q_patch, 1, idx_hd)
        scores = (q_byte * k_byte).sum(dim=-1).float() * self.scale
        attn_w = _segmented_softmax_by_patch(scores, patch_id, m_max).to(v_byte.dtype)

        weighted_v = (v_byte * attn_w.unsqueeze(-1)).reshape(bsz, seq_len, d_model)
        idx_d = patch_id.unsqueeze(-1).expand(-1, -1, d_model)
        pooled = torch.zeros((bsz, m_max, d_model), device=h_local.device, dtype=v_byte.dtype)
        pooled.scatter_add_(1, idx_d, weighted_v)
        patches = mean_patches + self.resid_drop(self.w_o(pooled))

        latent_in = _shift_patches_causal(patches, bos_patch)
        return latent_in, patch_id, mask_bool, intra_pos


class PatchCrossAttentionUnpooler(nn.Module):
    """Re-projection causale Patches -> Bytes sur les K_p derniers etats latents O(L * K_p * d).

    Chaque octet t dans le patch m interroge [latent_out[m], ..., latent_out[m - K_p + 1]],
    garantissant qu'aucun octet futur n'est visible tout en preservant la position intra-patch.
    """

    offsets: torch.Tensor

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        unpool_k: int = 4,
        max_intra_pos: int = 32,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) doit etre divisible par n_heads ({n_heads})")
        if unpool_k < 1:
            raise ValueError(f"unpool_k doit etre >= 1, recu {unpool_k}")
        if max_intra_pos < 1:
            raise ValueError(f"max_intra_pos doit etre >= 1, recu {max_intra_pos}")
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.head_dim = d_model // n_heads
        self.unpool_k = int(unpool_k)
        self.max_intra_pos = int(max_intra_pos)
        self.scale = self.head_dim**-0.5

        self.norm_q = RMSNorm(d_model)
        self.norm_kv = RMSNorm(d_model)
        self.intra_pos_emb = nn.Embedding(self.max_intra_pos, d_model)
        nn.init.normal_(self.intra_pos_emb.weight, mean=0.0, std=0.02)

        self.w_q = nn.Linear(d_model, d_model, bias=False)
        self.w_kv = nn.Linear(d_model, 2 * d_model, bias=False)
        self.w_o = nn.Linear(d_model, d_model, bias=False)
        nn.init.normal_(self.w_o.weight, mean=0.0, std=0.02 / (2.0**0.5))
        self.resid_drop = nn.Dropout(dropout)

        init_bias = torch.linspace(0.5, -1.0, self.unpool_k) if self.unpool_k > 1 else torch.zeros(1)
        self.patch_rel_bias = nn.Parameter(init_bias.unsqueeze(-1).repeat(1, n_heads).clone())
        self.register_buffer("offsets", torch.arange(self.unpool_k, dtype=torch.long), persistent=False)

    def forward(
        self,
        h_local: torch.Tensor,
        latent_out: torch.Tensor,
        patch_id: torch.Tensor,
        intra_pos: torch.Tensor,
        ste_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz, seq_len, d_model = h_local.shape
        q = self.w_q(self.norm_q(h_local) + self.intra_pos_emb(intra_pos).to(h_local.dtype)).view(
            bsz, seq_len, self.n_heads, self.head_dim
        )
        k_all, v_all = self.w_kv(self.norm_kv(latent_out)).chunk(2, dim=-1)

        raw_idx = patch_id.unsqueeze(-1) - self.offsets.view(1, 1, -1)
        valid = raw_idx >= 0
        safe_idx = raw_idx.clamp(min=0)
        flat_idx = safe_idx.reshape(bsz, seq_len * self.unpool_k).unsqueeze(-1).expand(-1, -1, d_model)

        k_win = torch.gather(k_all, 1, flat_idx).view(bsz, seq_len, self.unpool_k, self.n_heads, self.head_dim)
        v_win = torch.gather(v_all, 1, flat_idx).view(bsz, seq_len, self.unpool_k, self.n_heads, self.head_dim)

        scores = (q.unsqueeze(2) * k_win).sum(dim=-1).float() * self.scale + self.patch_rel_bias.float().view(
            1, 1, self.unpool_k, self.n_heads
        )
        scores = scores.masked_fill(~valid.unsqueeze(-1), -1e9)
        attn = F.softmax(scores, dim=2).to(v_win.dtype)

        ctx = (attn.unsqueeze(-1) * v_win).sum(dim=2).reshape(bsz, seq_len, d_model)
        out = self.resid_drop(self.w_o(ctx))
        if ste_scale is not None:
            out = out * ste_scale.to(dtype=out.dtype).unsqueeze(-1)
        return out


def _drop_candidate_boundaries(cand: torch.Tensor, p_drop: float, training: bool) -> torch.Tensor:
    """Desactive aleatoirement certaines frontieres candidates durant l'entrainement."""
    if (not training) or p_drop <= 0.0 or cand.size(1) <= 1:
        return cand
    keep = torch.rand_like(cand[:, 1:].float()) >= float(p_drop)
    out = cand.clone()
    out[:, 1:] = cand[:, 1:] & keep
    return out


class NaiveSpacePatcher(nn.Module):
    """Patcher naif pour la baseline M2_Byte_Patch_Flat (espace ASCII uniquement, sans Kpoli)."""

    def __init__(self, max_patch_len: int = 8, boundary_dropout: float = 0.0) -> None:
        super().__init__()
        self.max_patch_len = int(max_patch_len)
        self.boundary_dropout = float(boundary_dropout)

    def forward(
        self, x: torch.Tensor, h_local: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor]:
        bsz, seq_len = x.shape
        cand = torch.zeros(bsz, seq_len, device=x.device, dtype=torch.bool)
        if seq_len > 1:
            cand[:, 1:] = x[:, :-1] == 32  # Coupure uniquement apres espace ASCII
        cand = _drop_candidate_boundaries(cand, self.boundary_dropout, self.training)
        start_mask = _apply_deterministic_max_len(cand, can_split=None, max_patch_len=self.max_patch_len)
        zero = h_local.sum() * 0.0
        comp_ratio = torch.tensor(float(seq_len), device=x.device, dtype=torch.float32) / start_mask.sum(dim=1).float().mean().clamp(min=1.0)
        return start_mask, None, zero, comp_ratio


class DeterministicKpoliPatcher(nn.Module):
    """Version A (M3A_FaByte_Det) : separateurs + garde-fou strict UTF-8 & tons combinants par Kpoli."""

    is_cont_lut: torch.Tensor
    is_non_splittable_lut: torch.Tensor
    is_sep_lut: torch.Tensor

    def __init__(self, max_patch_len: int = 8, boundary_dropout: float = 0.0) -> None:
        super().__init__()
        self.max_patch_len = int(max_patch_len)
        self.boundary_dropout = float(boundary_dropout)
        self.register_buffer("is_cont_lut", torch.tensor(BYTE_IS_CONTINUATION, dtype=torch.bool))
        self.register_buffer("is_non_splittable_lut", torch.tensor(BYTE_IS_NON_SPLITTABLE, dtype=torch.bool))
        self.register_buffer("is_sep_lut", torch.tensor(BYTE_IS_SEPARATOR, dtype=torch.bool))

    def forward(
        self, x: torch.Tensor, h_local: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor]:
        bsz, seq_len = x.shape
        cand = torch.zeros(bsz, seq_len, device=x.device, dtype=torch.bool)
        if seq_len > 1:
            cand[:, 1:] = self.is_sep_lut[x[:, :-1]]
        cand = _drop_candidate_boundaries(cand, self.boundary_dropout, self.training)
        can_split = ~self.is_non_splittable_lut[x]
        start_mask = _apply_deterministic_max_len(cand, can_split=can_split, max_patch_len=self.max_patch_len)
        zero = h_local.sum() * 0.0
        comp_ratio = torch.tensor(float(seq_len), device=x.device, dtype=torch.float32) / start_mask.sum(dim=1).float().mean().clamp(min=1.0)
        return start_mask, None, zero, comp_ratio


class LearnedHNetKpoliPatcher(nn.Module):
    """Version B (M3B_FaByte_Learned) : routeur appris style H-Net + garde-fou Kpoli (UTF-8 & tons).

    Calcule la dissimilarite cosinus causale entre q(h_t) et k(h_{t-1}), impose p_t = 0
    sur tous les octets de continuation UTF-8 (10xx) et diacritiques combinants (0xCC/0xCD),
    applique un gate STE sur le dechunking et optimise la Ratio Loss exacte de compression cible N.
    """

    is_cont_lut: torch.Tensor
    is_non_splittable_lut: torch.Tensor

    def __init__(self, d_model: int, target_ratio: float = 4.0) -> None:
        super().__init__()
        if target_ratio <= 1.0:
            raise ValueError(f"target_ratio doit etre > 1.0, recu {target_ratio}")
        self.target_ratio = float(target_ratio)
        self.register_buffer("is_cont_lut", torch.tensor(BYTE_IS_CONTINUATION, dtype=torch.bool))
        self.register_buffer("is_non_splittable_lut", torch.tensor(BYTE_IS_NON_SPLITTABLE, dtype=torch.bool))

        self.w_q = nn.Linear(d_model, d_model, bias=False)
        self.w_k = nn.Linear(d_model, d_model, bias=False)
        self.logit_scale = nn.Parameter(torch.tensor(2.0, dtype=torch.float32))
        self.logit_bias = nn.Parameter(torch.tensor(-2.2, dtype=torch.float32))

    def compute_ratio_loss(self, start_mask: torch.Tensor, probs: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        """Perte de compression exacte H-Net sur les positions valides non-continuation."""
        if not bool(valid.any().item()):
            return probs.sum() * 0.0
        f_rate = start_mask[valid].to(probs.dtype).mean()
        g_prob = probs[valid].mean()
        n_target = self.target_ratio
        return (n_target / (n_target - 1.0)) * ((n_target - 1.0) * f_rate * g_prob + (1.0 - f_rate) * (1.0 - g_prob))

    def forward(
        self, x: torch.Tensor, h_local: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, seq_len, _ = h_local.shape
        device = h_local.device
        dtype = h_local.dtype

        if seq_len > 1:
            q = F.normalize(self.w_q(h_local[:, 1:, :]).float(), dim=-1, eps=1e-6)
            k_prev = F.normalize(self.w_k(h_local[:, :-1, :]).float(), dim=-1, eps=1e-6)
            cos_sim = (q * k_prev).sum(dim=-1)
            logits = self.logit_scale * (1.0 - cos_sim) + self.logit_bias
            p_tail = torch.sigmoid(logits)
            p_all = torch.cat([torch.ones(bsz, 1, device=device, dtype=torch.float32), p_tail], dim=1)
        else:
            p_all = torch.ones(bsz, 1, device=device, dtype=torch.float32)

        allowed = ~self.is_non_splittable_lut[x]
        allowed[:, 0] = True

        # Garde-fou structurel : aucun decoupage possible sur octet de continuation 10xx
        p_guarded = p_all * allowed.to(p_all.dtype)
        start_mask = (p_guarded >= 0.5) & allowed
        start_mask[:, 0] = True

        conf = torch.where(start_mask, p_guarded, 1.0 - p_guarded)
        ste_scale = (conf + (1.0 - conf).detach()).to(dtype)

        valid = allowed.clone()
        valid[:, 0] = False
        ratio_loss = self.compute_ratio_loss(start_mask, p_guarded, valid)
        comp_ratio = torch.tensor(float(seq_len), device=device, dtype=torch.float32) / start_mask.sum(dim=1).float().mean().clamp(min=1.0)
        return start_mask, ste_scale, ratio_loss, comp_ratio
