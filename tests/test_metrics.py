"""Tests unitaires pour le calcul Bits-Per-Byte (BPB), accents UTF-8 et bruit."""

from __future__ import annotations

import math

import torch

from gbebyte.data import SimpleByteBPE
from gbebyte.metrics import (
    compute_bpb_from_ce,
    compute_bpb_from_mean_token_loss,
    compute_byte_accent_metrics,
    inject_french_typo_noise,
)
from gbebyte.utf8_fa import text_to_bytes


def test_uniform_256_logits_give_8_bpb():
    logits = torch.zeros(2, 16, 256)
    targets = torch.randint(0, 256, (2, 16))
    metrics = compute_byte_accent_metrics(logits, targets)
    assert abs(metrics["global_bpb"] - 8.0) < 1e-4


def test_bpb_conversion_identities():
    ce_sum = 100.0 * math.log(2.0) * 2.5
    assert abs(compute_bpb_from_ce(ce_sum, 100) - 2.5) < 1e-6
    assert abs(compute_bpb_from_mean_token_loss(math.log(2.0) * 5.0, n_tokens=50, n_utf8_bytes=100) - 2.5) < 1e-6


def test_accented_byte_split_metrics():
    raw = text_to_bytes("éàç abc")
    targets = torch.tensor([raw], dtype=torch.long)
    logits = torch.zeros(1, len(raw), 256)
    # Donne une confiance elevee sur les octets de continuation 10xx (0x80..0xBF)
    logits[:, :, 0x80:0xC0] = 2.0
    m = compute_byte_accent_metrics(logits, targets)
    assert m["continuation_bpb"] < m["ascii_bpb"]
    assert not math.isnan(m["multibyte_start_bpb"])
    assert not math.isnan(m["accented_byte_bpb"])


def test_french_typo_noise_deterministic():
    txt = "L'intelligence artificielle à Cotonou et Abomey-Calavi évalue l'état."
    assert inject_french_typo_noise(txt, noise_rate=0.0, seed=42) == txt
    n1 = inject_french_typo_noise(txt, noise_rate=0.15, seed=42)
    n2 = inject_french_typo_noise(txt, noise_rate=0.15, seed=42)
    assert n1 == n2
    assert n1 != txt


def test_simple_byte_bpe_roundtrip():
    corpus = "L'école à Cotonou évalue l'état du maïs et du riz. " * 20
    tok = SimpleByteBPE.train(corpus, vocab_size=300, min_frequency=2)
    assert 256 < tok.get_vocab_size() <= 300
    enc = tok.encode("L'école à Cotonou : ɛ, ɔ!")
    assert tok.decode(enc.ids) == "L'école à Cotonou : ɛ, ɔ!"
