"""Tests unitaires v0.7 : temperature sampling, plafonnement d'epoques, sources Fongbe et best_val.pt."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import pytest
import torch

import gbebyte
from gbebyte.data import (
    _extract_text_from_row,
    _stream_hf_texts,
    compute_balanced_train_weights,
)
from gbebyte.train_benchmark import run_benchmark


def test_compute_balanced_train_weights_caps_low_resource_epochs():
    """Verifie l'equilibrage par temperature et le plafond strict d'epoques sur Fongbe."""
    unique = {"fr": 91_400_000, "yo": 60_650_000, "fon": 3_790_000}
    max_bytes = 256_000_000
    cap = 3.5

    w = compute_balanced_train_weights(unique, max_bytes_seen=max_bytes, sampling_alpha=0.5, max_epochs_per_lang=cap)
    assert set(w.keys()) == {"fr", "yo", "fon"}
    assert abs(sum(w.values()) - 1.0) < 1e-5

    for lk, u_bytes in unique.items():
        epochs = (max_bytes * w[lk]) / float(u_bytes)
        assert epochs <= cap + 1e-4, f"Depassement d'epoques pour {lk}: {epochs:.4f} > {cap}"

    # Sans plafonnement, le temperature sampling donne davantage de poids au Fongbe
    w_uncapped = compute_balanced_train_weights(unique, max_bytes_seen=0, sampling_alpha=0.5, max_epochs_per_lang=0.0)
    assert w["fon"] < w_uncapped["fon"]
    assert abs(sum(w_uncapped.values()) - 1.0) < 1e-5


def test_extract_text_from_row_and_sentence_grouping(monkeypatch):
    """Verifie l'extraction multi-schemas et le regroupement de phrases courtes Fongbe."""
    assert _extract_text_from_row({"text": "Fɔngbè nyí gbe ɖé."}, "text") == "Fɔngbè nyí gbe ɖé."
    assert (
        _extract_text_from_row({"headline": "Àkọlé", "text": "Ìròyìn Yorùbá"}, "headline_text")
        == "Àkọlé\nÌròyìn Yorùbá"
    )
    assert _extract_text_from_row({"Fon_Sentence": "Nǔkplɔ́nmɛ ɖò Benɛɛto mɛ"}, "fon_sentence") == "Nǔkplɔ́nmɛ ɖò Benɛɛto mɛ"
    assert (
        _extract_text_from_row(
            {
                "messages": [
                    {"role": "user", "content": "Traduire en fon : Bonjour"},
                    {"role": "assistant", "content": "A fɔ́n ganjí à?"},
                ]
            },
            "messages_assistant",
        )
        == "A fɔ́n ganjí à?"
    )

    fake_rows = [
        {"Fon_Sentence": f"Nǔkplɔ́nmɛ ɖò Benɛɛto mɛ sín azɔ̌ tɔn lɛ {i}."}
        for i in range(12)
    ]

    import sys
    import types

    fake_datasets = types.SimpleNamespace(load_dataset=lambda *args, **kwargs: iter(fake_rows))
    monkeypatch.setitem(sys.modules, "datasets", fake_datasets)
    docs = list(
        _stream_hf_texts(
            "FrancophonIA/Fon_French_Daily_Dialogues_Parallel_Data",
            "default",
            min_len=60,
            field_mode="fon_sentence",
            group_target_chars=180,
        )
    )
    assert len(docs) >= 2
    assert all(len(d) >= 60 for d in docs)
    assert all("Nǔkplɔ́nmɛ" in d for d in docs)


def test_per_lang_val_tracking_and_best_val_checkpoint_eval(tmp_path):
    """Verifie training_curves.csv par langue, best_val.pt et --eval-best-checkpoint."""
    out_dir = tmp_path / "run_v07"
    last_ckpt = tmp_path / "last_fp16.pt"
    best_ckpt = tmp_path / "best_fp16.pt"

    args = argparse.Namespace(
        task="african_trilingual",
        quick=True,
        wiki_only=False,
        device="cpu",
        out_dir=str(out_dir),
        zip_path="",
        target_mb=0.2,
        target_fr_mb=0.1,
        target_yo_mb=0.1,
        target_fon_mb=0.1,
        max_bytes_seen=24_576,
        d_model=64,
        n_layers=2,
        n_heads=4,
        d_ff=128,
        seq_len=128,
        batch_size=4,
        grad_accum=2,
        bpe_vocab=512,
        pooling_mode="gated",
        unpool_k=4,
        local_window=16,
        boundary_dropout=0.15,
        grad_checkpoint=True,
        models="M3A_FaByte_Det",
        save_checkpoint_model="M3A_FaByte_Det",
        checkpoint_path=str(last_ckpt),
        best_checkpoint_path=str(best_ckpt),
        eval_best_checkpoint=True,
        eval_points=4,
        sampling_alpha=0.5,
        max_epochs_per_lang=3.5,
        resume_checkpoint="",
        resume_model="",
        save_every_bytes=0,
        iso_params=True,
        time_match_bpe=False,
        lr=4e-4,
        seed=42,
    )
    res = run_benchmark(args)
    assert res["metadata"]["version"] == gbebyte.__version__
    assert last_ckpt.exists()
    assert best_ckpt.exists()

    m3 = [r for r in res["results"] if r["model"] == "M3A_FaByte_Det"][0]
    assert m3["evaluated_checkpoint"] == "best_val"
    assert m3["best_val_step"] > 0
    assert m3["best_val_bytes_seen"] > 0

    with (out_dir / "training_curves.csv").open(encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["model"] == "M3A_FaByte_Det"]
    assert len(rows) >= 2
    for col in ("val_macro_bpb", "val_fr_bpb", "val_yo_bpb", "val_fon_bpb", "is_best"):
        assert col in rows[0]
    min_macro = min(float(r["val_macro_bpb"]) for r in rows)
    assert abs(float(m3["best_val_bpb"]) - round(min_macro, 4)) <= 1e-4

    best_payload = torch.load(best_ckpt, map_location="cpu", weights_only=False)
    assert best_payload["metadata"]["summary"]["evaluated_checkpoint"] == "best_val"
    last_payload = torch.load(last_ckpt, map_location="cpu", weights_only=False)
    assert last_payload["metadata"]["summary"]["evaluated_checkpoint"] == "last"
