"""Metriques agnostiques au tokeniseur (Bits-Per-Byte), accents UTF-8 et bruit typographique."""

from __future__ import annotations

import math
import random
import unicodedata

import torch
import torch.nn.functional as F

from gbebyte.utf8_fa import BYTE_IS_CONTINUATION, BYTE_IS_MULTIBYTE_START


_FRENCH_ACCENT_DROPS = str.maketrans(
    "éèêëàâäùûüôöîïçÿÉÈÊËÀÂÄÙÛÜÔÖÎÏÇŸ",
    "eeeeaaauuuooiicyEEEEAAAUUUOOIICY",
)
_ACCENTED_CHARS = set("éèêëàâäùûüôöîïçÿÉÈÊËÀÂÄÙÛÜÔÖÎÏÇŸ")


def compute_bpb_from_ce(ce_nats_sum: float, n_utf8_bytes: int) -> float:
    """Convertit une somme de cross-entropy (nats) en Bits-Per-Byte (BPB)."""
    if n_utf8_bytes <= 0:
        raise ValueError(f"n_utf8_bytes doit etre > 0, recu {n_utf8_bytes}")
    return float(ce_nats_sum) / (math.log(2.0) * float(n_utf8_bytes))


def compute_bpb_from_mean_token_loss(
    mean_loss_nats: float, n_tokens: int, n_utf8_bytes: int
) -> float:
    """Convertit la perte moyenne par token (BPE ou octet) en Bits-Per-Byte exact."""
    return compute_bpb_from_ce(float(mean_loss_nats) * float(n_tokens), n_utf8_bytes)


@torch.no_grad()
def compute_byte_accent_metrics(
    logits: torch.Tensor, targets: torch.Tensor, ignore_index: int = -100
) -> dict[str, float]:
    """Calcule le BPB global et le decoupe selon le role UTF-8 (ASCII vs accentues multi-octets)."""
    flat_logits = logits.reshape(-1, logits.size(-1)).float()
    flat_targets = targets.reshape(-1).to(torch.long)

    valid_mask = flat_targets != int(ignore_index)
    if not bool(valid_mask.any().item()):
        return {
            "global_bpb": float("nan"),
            "ascii_bpb": float("nan"),
            "multibyte_start_bpb": float("nan"),
            "continuation_bpb": float("nan"),
            "accented_byte_bpb": float("nan"),
        }

    v_logits = flat_logits[valid_mask]
    v_targets = flat_targets[valid_mask]
    ce_bits = F.cross_entropy(v_logits, v_targets, reduction="none") / math.log(2.0)

    is_cont_lut = torch.tensor(BYTE_IS_CONTINUATION, device=v_targets.device, dtype=torch.bool)
    is_mb_start_lut = torch.tensor(BYTE_IS_MULTIBYTE_START, device=v_targets.device, dtype=torch.bool)

    is_ascii = v_targets < 128
    is_mb_start = is_mb_start_lut[v_targets]
    is_cont = is_cont_lut[v_targets]
    is_non_ascii = v_targets >= 128

    def _masked_mean(mask: torch.Tensor) -> float:
        if not bool(mask.any().item()):
            return float("nan")
        return float(ce_bits[mask].mean().item())

    return {
        "global_bpb": float(ce_bits.mean().item()),
        "ascii_bpb": _masked_mean(is_ascii),
        "multibyte_start_bpb": _masked_mean(is_mb_start),
        "continuation_bpb": _masked_mean(is_cont),
        "accented_byte_bpb": _masked_mean(is_non_ascii),
    }


def inject_french_typo_noise(text: str, noise_rate: float = 0.05, seed: int = 42) -> str:
    """Injecte des coquilles realistes en francais (accents omis, inversions, espaces manquants)."""
    if noise_rate <= 0.0 or len(text) < 2:
        return text
    rng = random.Random(seed)
    chars = list(text)
    out: list[str] = []
    i = 0
    n = len(chars)
    while i < n:
        ch = chars[i]
        if rng.random() < noise_rate:
            if ch in _ACCENTED_CHARS:
                if rng.random() < 0.70:
                    out.append(ch.translate(_FRENCH_ACCENT_DROPS))
                elif i + 1 < n:
                    out.append(chars[i + 1])
                    out.append(ch)
                    i += 1
            elif ch == " ":
                # Omet un espace ou le double occasionnellement
                if rng.random() < 0.30:
                    out.append("  ")
            else:
                r = rng.random()
                if r < 0.45 and i + 1 < n and chars[i + 1] != "\n":
                    out.append(chars[i + 1])
                    out.append(ch)
                    i += 1
                elif r < 0.75:
                    out.append(ch)
                    out.append(ch)
                # Sinon suppression du caractere (~25%)
        else:
            out.append(ch)
        i += 1
    return "".join(out)


_AFRICAN_BASE_MAP = {"ɛ": "e", "ɔ": "o", "ɖ": "d", "Ɛ": "E", "Ɔ": "O", "Ɖ": "D"}


def _strip_tonal_or_accent(ch: str) -> str:
    nfd = unicodedata.normalize("NFD", ch)
    stripped = "".join(_AFRICAN_BASE_MAP.get(c, c) for c in nfd if unicodedata.category(c) != "Mn")
    return stripped


def _is_non_ascii_or_tonal(ch: str) -> bool:
    if ord(ch) >= 128:
        return True
    return False


def inject_multilingual_typo_noise(text: str, noise_rate: float = 0.05, seed: int = 42) -> str:
    """Injecte des coquilles multilingues (FR/YO/FON : suppression d'accents, tons, points souscrits, inversions)."""
    if noise_rate <= 0.0 or len(text) < 2:
        return text
    rng = random.Random(seed)
    chars = list(text)
    out: list[str] = []
    i = 0
    n = len(chars)
    while i < n:
        ch = chars[i]
        if rng.random() < noise_rate:
            if unicodedata.category(ch) == "Mn":
                # Omet occasionnellement une marque combinante (ton ou point souscrit)
                if rng.random() >= 0.80:
                    out.append(ch)
            elif _is_non_ascii_or_tonal(ch):
                stripped = _strip_tonal_or_accent(ch)
                if stripped != ch and rng.random() < 0.75:
                    out.append(stripped)
                elif (
                    i + 1 < n
                    and chars[i + 1] != "\n"
                    and unicodedata.category(chars[i + 1]) != "Mn"
                ):
                    out.append(chars[i + 1])
                    out.append(ch)
                    i += 1
                else:
                    out.append(ch)
            elif ch == " ":
                if rng.random() < 0.30:
                    out.append("  ")
            else:
                r = rng.random()
                if (
                    r < 0.45
                    and i + 1 < n
                    and chars[i + 1] != "\n"
                    and unicodedata.category(chars[i + 1]) != "Mn"
                ):
                    out.append(chars[i + 1])
                    out.append(ch)
                    i += 1
                elif r < 0.75:
                    out.append(ch)
                    out.append(ch)
        else:
            out.append(ch)
        i += 1
    return "".join(out)
