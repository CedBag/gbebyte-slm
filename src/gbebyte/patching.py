"""Modules de regroupement dynamique d'octets (Patching) strictement causaux.

Contient :
- pool_and_shift_patches : agregation par moyenne + decalage causal strict P_{m-1}
- dechunk_patches : re-expansion O(L) avec support Straight-Through Estimator (STE)
- NaiveSpacePatcher (baseline M2) : coupure sur espace sans garde-fou UTF-8
- DeterministicKpoliPatcher (Version A, M3A) : separateurs + garde-fou Kpoli gauche
- LearnedHNetKpoliPatcher (Version B, M3B) : routeur cosinus + Ratio Loss H-Net + garde-fou Kpoli
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from gbebyte.utf8_fa import BYTE_IS_CONTINUATION, BYTE_IS_SEPARATOR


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
    """Version A (M3A_FaByte_Det) : separateurs + garde-fou strict UTF-8 par Kpoli gauche."""

    is_cont_lut: torch.Tensor
    is_sep_lut: torch.Tensor

    def __init__(self, max_patch_len: int = 8, boundary_dropout: float = 0.0) -> None:
        super().__init__()
        self.max_patch_len = int(max_patch_len)
        self.boundary_dropout = float(boundary_dropout)
        self.register_buffer("is_cont_lut", torch.tensor(BYTE_IS_CONTINUATION, dtype=torch.bool))
        self.register_buffer("is_sep_lut", torch.tensor(BYTE_IS_SEPARATOR, dtype=torch.bool))

    def forward(
        self, x: torch.Tensor, h_local: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor]:
        bsz, seq_len = x.shape
        cand = torch.zeros(bsz, seq_len, device=x.device, dtype=torch.bool)
        if seq_len > 1:
            cand[:, 1:] = self.is_sep_lut[x[:, :-1]]
        cand = _drop_candidate_boundaries(cand, self.boundary_dropout, self.training)
        can_split = ~self.is_cont_lut[x]
        start_mask = _apply_deterministic_max_len(cand, can_split=can_split, max_patch_len=self.max_patch_len)
        zero = h_local.sum() * 0.0
        comp_ratio = torch.tensor(float(seq_len), device=x.device, dtype=torch.float32) / start_mask.sum(dim=1).float().mean().clamp(min=1.0)
        return start_mask, None, zero, comp_ratio


class LearnedHNetKpoliPatcher(nn.Module):
    """Version B (M3B_FaByte_Learned) : routeur appris style H-Net + garde-fou Kpoli gauche.

    Calcule la dissimilarite cosinus causale entre q(h_t) et k(h_{t-1}), impose p_t = 0
    sur tous les octets de continuation UTF-8 (i in {8..11}, SA..TURUKPE), applique un gate
    STE sur le dechunking et optimise la Ratio Loss exacte de compression cible N.
    """

    is_cont_lut: torch.Tensor

    def __init__(self, d_model: int, target_ratio: float = 4.0) -> None:
        super().__init__()
        if target_ratio <= 1.0:
            raise ValueError(f"target_ratio doit etre > 1.0, recu {target_ratio}")
        self.target_ratio = float(target_ratio)
        self.register_buffer("is_cont_lut", torch.tensor(BYTE_IS_CONTINUATION, dtype=torch.bool))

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

        allowed = ~self.is_cont_lut[x]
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
