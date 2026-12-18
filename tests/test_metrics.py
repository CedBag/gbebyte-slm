"""Tests unitaires pour le calcul Bits-Per-Byte (BPB), accents UTF-8 et bruit."""

from __future__ import annotations

import math

import torch

from gbebyte.data import SimpleByteBPE, prepare_synthetic_trilingual_corpus
from gbebyte.metrics import (
    compute_bpb_from_ce,
    compute_bpb_from_mean_token_loss,
    compute_byte_accent_metrics,
    inject_french_typo_noise,
    inject_multilingual_typo_noise,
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


def test_multilingual_typo_noise_deterministic_and_valid_utf8():
    txt = "Nǔkplɔ́nmɛ ɖò Benɛɛto, Ìlera ní Yorùbá pè ní oògùn ọrọ̀, l'intelligence artificielle."
    assert inject_multilingual_typo_noise(txt, noise_rate=0.0, seed=42) == txt
    n1 = inject_multilingual_typo_noise(txt, noise_rate=0.15, seed=42)
    n2 = inject_multilingual_typo_noise(txt, noise_rate=0.15, seed=42)
    assert n1 == n2
    assert n1 != txt
    assert n1.encode("utf-8").decode("utf-8") == n1


def test_synthetic_trilingual_corpus_splits_cleanly(tmp_path):
    stats = prepare_synthetic_trilingual_corpus(tmp_path, target_mb=0.30, seed=42)
    assert stats["train_bytes"] > 0
    assert stats["val_bytes"] > 0
    assert stats["test_bytes"] > 0
    for name in ("train.bin", "val.bin", "test.bin", "test_fr.bin", "test_yo.bin", "test_fon.bin"):
        p = tmp_path / name
        assert p.exists() and p.stat().st_size > 0
        decoded = p.read_bytes().decode("utf-8", errors="strict")
        assert len(decoded) > 0
