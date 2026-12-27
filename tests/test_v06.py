"""Tests unitaires v0.6 : KV-cache hierarchique exact, deduplication Fongbe, fix bpt_val et reprise."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pytest
import torch

import gbebyte
from gbebyte.data import (
    _deduplicate_paragraphs,
    _doc_word_shingles,
    _has_excessive_internal_repetition,
    _is_jw_boilerplate,
)
from gbebyte.embedding import CausalConvSwiGLUBlock
from gbebyte.infer import generate_from_checkpoint
from gbebyte.model import GbeByteConfig, GbeByteSLM, repack_extracted_checkpoint
from gbebyte.patching import LightweightGatedPooler, PositionModulatedDechunk
from gbebyte.train_benchmark import run_benchmark
from gbebyte.transformer import CausalSelfAttention
from gbebyte.utf8_fa import text_to_bytes


@pytest.mark.parametrize("window_size", [None, 6])
def test_causal_self_attention_kv_cache_matches_full_forward(window_size):
    """Verifie l'identite numerique (< 1e-4) entre passe complete et pas-a-pas avec KV-cache."""
    torch.manual_seed(11)
    attn = CausalSelfAttention(d_model=32, n_heads=4, dropout=0.0, max_seq_len=64, window_size=window_size)
    attn.eval()

    x = torch.randn(2, 18, 32)
    with torch.no_grad():
        full_out = attn(x)

        prefill_out, kv = attn(x[:, :7, :], kv_cache=None, use_cache=True)
        step_outs = [prefill_out]
        for t in range(7, 18):
            out_t, kv = attn(x[:, t : t + 1, :], kv_cache=kv, use_cache=True)
            step_outs.append(out_t)
        cached_out = torch.cat(step_outs, dim=1)

    max_diff = (full_out - cached_out).abs().max().item()
    assert max_diff < 1e-4, f"Ecart KV-cache attention (window={window_size}) : {max_diff}"


def test_conv_pooler_dechunk_step_primitives_match_batch():
    """Verifie l'identite numerique de forward_with_state, pool_single_patch et dechunk_single_step."""
    torch.manual_seed(22)
    blk = CausalConvSwiGLUBlock(d_model=32, kernel_size=4, dilation=2, d_ff=64)
    blk.eval()
    x = torch.randn(2, 11, 32)
    with torch.no_grad():
        y_full = blk(x)
        y_pre, st = blk.forward_with_state(x[:, :4, :], None)
        outs = [y_pre]
        for t in range(4, 11):
            yt, st = blk.forward_with_state(x[:, t : t + 1, :], st)
            outs.append(yt)
        y_step = torch.cat(outs, dim=1)
    assert (y_full - y_step).abs().max().item() < 1e-4

    pooler = LightweightGatedPooler(d_model=32, n_groups=4, max_intra_pos=16)
    pooler.eval()
    h = torch.randn(2, 8, 32)
    mask = torch.tensor([[True, False, False, True, False, True, False, False]] * 2)
    bos = torch.randn(1, 1, 32)
    with torch.no_grad():
        latent_in, _, _, _ = pooler(h, mask, bos)
        p0_single = pooler.pool_single_patch(h[:, :3, :])
        p1_single = pooler.pool_single_patch(h[:, 3:5, :])
    assert (latent_in[:, 1:2, :] - p0_single).abs().max().item() < 1e-5
    assert (latent_in[:, 2:3, :] - p1_single).abs().max().item() < 1e-5

    dechunk = PositionModulatedDechunk(d_model=32, max_intra_pos=16)
    with torch.no_grad():
        dechunk.pos_scale.weight.normal_(0.0, 0.1)
        dechunk.pos_shift.weight.normal_(0.0, 0.1)
        lat = torch.randn(2, 1, 32)
        patch_id = torch.zeros(2, 3, dtype=torch.long)
        intra_pos = torch.tensor([[0, 1, 2], [0, 1, 2]], dtype=torch.long)
        d_full = dechunk(lat, patch_id, intra_pos)
        for pos in range(3):
            d_step = dechunk.dechunk_single_step(lat, pos)
            assert (d_full[:, pos : pos + 1, :] - d_step).abs().max().item() < 1e-5


@pytest.mark.parametrize(
    ("arch_type", "pooling_mode"),
    [
        ("bpe", "mean"),
        ("byte_naive", "mean"),
        ("byte_patch_flat", "mean"),
        ("byte_patch_flat", "gated"),
        ("fabyte_det", "mean"),
        ("fabyte_det", "gated"),
        ("fabyte_learned", "mean"),
        ("fabyte_learned", "gated"),
    ],
)
def test_kv_cache_exact_generation_all_architectures(arch_type, pooling_mode):
    """Verifie que generate(..., use_cache=True) et use_cache=False donnent les memes tokens."""
    torch.manual_seed(33)
    cfg = GbeByteConfig(
        arch_type=arch_type,
        vocab_size=128 if arch_type == "bpe" else 256,
        d_model=32,
        n_layers=2,
        n_heads=4,
        d_ff=64,
        max_seq_len=64,
        max_patch_len=5,
        local_window_size=6,
        pooling_mode=pooling_mode,
        grad_checkpoint=False,
    )
    model = GbeByteSLM(cfg)
    model.eval()

    if arch_type == "bpe":
        prompts = [
            torch.tensor([[1, 5, 19, 3, 42, 7]], dtype=torch.long),
            torch.tensor([[9]], dtype=torch.long),
        ]
    else:
        prompts = [
            torch.tensor([text_to_bytes("Nǔkplɔ́nmɛ à Cotonou.")[:14]], dtype=torch.long),
            torch.tensor([text_to_bytes("A")], dtype=torch.long),
        ]

    for p in prompts:
        out_uncached = model.generate(p, max_new_tokens=20, temperature=0.0, use_cache=False)
        out_cached = model.generate(p, max_new_tokens=20, temperature=0.0, use_cache=True)
        assert torch.equal(out_uncached, out_cached), f"Divergence KV-cache sur {arch_type}/{pooling_mode}"


def test_fongbe_surgical_deduplication_helpers():
    """Verifie les filtres de deduplication chirurgicale Fongbe/Yoruba."""
    seen_p: set[bytes] = set()
    p1 = "Nǔkplɔ́nmɛ ɖò Benɛɛto mɛ nyí nǔ tàjì nú gbɛ̀tɔ́ lɛ́ bǐ ɖò gbɛ̀ mɛ."
    p2 = "Wěmàxòkplé sùpípù tɔn ɔ nɔ́ kplé gbètóxwé gègě ɖò Benɛɛ kpo Tógó kpo."
    txt1 = f"{p1}\n{p2}\n"
    txt2 = f"{p1}\nAzɔ̌xwé yɔ̀yɔ̌ lɛ́ ń wà nǔnywɛ xwítíxwítí ɖò Kutɔnu."

    c1, kept1, drop1 = _deduplicate_paragraphs(txt1, seen_p, min_para_len=40)
    assert kept1 == 2 and drop1 == 0 and p1 in c1 and p2 in c1

    c2, kept2, drop2 = _deduplicate_paragraphs(txt2, seen_p, min_para_len=40)
    assert drop2 == 1 and kept2 == 1 and p1 not in c2 and "Kutɔnu" in c2

    sh_a = _doc_word_shingles("Fɔngbè nyí gbe ɖé bɔ gbèzǐn kpo wuntun lɛ́ kpo ɖò tàjí tɔn", k=5)
    sh_b = _doc_word_shingles("Fɔngbè nyí gbe ɖé bɔ gbèzǐn kpo wuntun lɛ́ kpo ɖò Benɛɛ", k=5)
    assert len(sh_a) >= 5
    overlap = sum(1 for s in sh_a if s in sh_b) / float(len(sh_a))
    assert overlap > 0.5

    assert _has_excessive_internal_repetition(" ".join(["tokpɔnla"] * 35))
    assert not _has_excessive_internal_repetition(
        "Àwọn ọmọ ilé ẹ̀kọ́ gíga ní Ìbàdàn àti Cotonou ń ṣe ìwádìí ìmọ̀ sáyẹ́ǹsì "
        "fún ìdàgbàsókè iṣẹ́ àgbẹ̀ àti ìlera ní ilẹ̀ Áfíríkà lójoojúmọ́ pẹ̀lú ìmọ̀ ẹ̀rọ."
    )

    assert _is_jw_boilerplate("Nukplonme Jehovah tɔn ɖò wol.jw.org")
    assert _is_jw_boilerplate("Publie par Watchtower Bible Society")
    assert not _is_jw_boilerplate("Tokpɔnla Kutɔnu tɔn ɖò Benɛɛto mɛ.")


def test_bpt_val_fix_and_resume_checkpoint_end_to_end(tmp_path):
    """Verifie bpt_val dans fertility, --resume-checkpoint, --save-every-bytes et infer."""
    out1 = tmp_path / "run1"
    ckpt1 = tmp_path / "ckpt_v1.pt"
    args1 = argparse.Namespace(
        task="african_trilingual",
        quick=True,
        wiki_only=False,
        device="cpu",
        out_dir=str(out1),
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
        models="M0_BPE_FR_Transfer,M3A_FaByte_Det",
        save_checkpoint_model="M3A_FaByte_Det",
        checkpoint_path=str(ckpt1),
        resume_checkpoint="",
        resume_model="",
        save_every_bytes=8_000,
        sampling_alpha=0.5,
        max_epochs_per_lang=3.5,
        best_checkpoint_path="",
        eval_best_checkpoint=False,
        eval_points=6,
        iso_params=True,
        time_match_bpe=False,
        lr=4e-4,
        seed=42,
    )
    res1 = run_benchmark(args1)
    assert res1["metadata"]["version"] == gbebyte.__version__
    assert "val" in res1["metadata"]["bpe_fertility"]["fr_transfer"]
    assert "test" in res1["metadata"]["bpe_fertility"]["fr_transfer"]
    assert ckpt1.exists()

    m3_r1 = [r for r in res1["results"] if r["model"] == "M3A_FaByte_Det"][0]
    assert m3_r1["prior_bytes_seen"] == 0
    assert m3_r1["cumulative_bytes_seen"] == m3_r1["bytes_seen"]

    out2 = tmp_path / "run2"
    ckpt2 = tmp_path / "ckpt_v2.pt"
    args2 = argparse.Namespace(**vars(args1))
    args2.out_dir = str(out2)
    args2.models = "M3A_FaByte_Det"
    args2.resume_checkpoint = str(ckpt1)
    args2.resume_model = "M3A_FaByte_Det"
    args2.checkpoint_path = str(ckpt2)
    args2.seed = 99
    res2 = run_benchmark(args2)
    assert res2["metadata"]["version"] == gbebyte.__version__
    assert res2["metadata"]["resume_checkpoint"] == str(ckpt1)
    m3_r2 = res2["results"][0]
    assert m3_r2["prior_bytes_seen"] == m3_r1["bytes_seen"]
    assert m3_r2["cumulative_bytes_seen"] == m3_r1["bytes_seen"] + m3_r2["bytes_seen"]
    assert ckpt2.exists()

    # Verification incompatibilite architecture / dimension sur --resume-checkpoint
    args_bad = argparse.Namespace(**vars(args2))
    args_bad.out_dir = str(tmp_path / "run_bad")
    args_bad.models = "M2_Byte_Patch_Flat"
    args_bad.resume_model = "M2_Byte_Patch_Flat"
    args_bad.save_checkpoint_model = ""
    with pytest.raises(ValueError):
        run_benchmark(args_bad)

    # Inference via infer.py (cache vs no-cache greedy identique + stats)
    txt_c, stats = generate_from_checkpoint(
        str(ckpt2), "Nǔkplɔ́nmɛ", max_new_bytes=20, temperature=0.0, device="cpu", use_cache=True, return_stats=True
    )
    txt_u = generate_from_checkpoint(
        str(ckpt2), "Nǔkplɔ́nmɛ", max_new_bytes=20, temperature=0.0, device="cpu", use_cache=False, return_stats=False
    )
    assert txt_c == txt_u
    assert stats["new_bytes"] == 20.0
    assert stats["bytes_per_s"] > 0.0
    assert json.loads((out1 / "metadata.json").read_text(encoding="utf-8"))["version"] == gbebyte.__version__


def test_unpacked_checkpoint_repack_and_lazy_bpe(tmp_path, monkeypatch):
    """Verifie le rechargement d'un dossier PyTorch dezippe (avec/sans dotfiles) et le BPE paresseux."""
    import shutil
    import zipfile
    import gbebyte.train_benchmark as tb

    torch.manual_seed(77)
    cfg = GbeByteConfig(
        arch_type="fabyte_det",
        vocab_size=256,
        d_model=64,
        n_layers=2,
        n_heads=4,
        d_ff=128,
        local_d_ff=64,
        max_seq_len=2048,
        pooling_mode="gated",
    )
    m_orig = GbeByteSLM(cfg)
    ckpt_pt = tmp_path / "model_fp16.pt"
    m_orig.save_checkpoint(ckpt_pt, dtype=torch.float16, metadata={"summary": {"bytes_seen": 12345}})

    extracted = tmp_path / "kaggle_auto_unzipped"
    with zipfile.ZipFile(ckpt_pt, "r") as zf:
        zf.extractall(extracted)

    # 1. Chargement direct depuis le dossier contenant data.pkl
    m_dir, p_dir = GbeByteSLM.from_checkpoint(extracted, map_location="cpu")
    assert p_dir["metadata"]["summary"]["bytes_seen"] == 12345
    for (_, v1), (_, v2) in zip(m_orig.state_dict().items(), m_dir.state_dict().items()):
        assert torch.allclose(v1.float(), v2.float(), atol=1e-2)

    # 2. Suppression des dotfiles (simulation comportement Kaggle) puis repack explicite
    for item in list(extracted.rglob("*")):
        if item.name.startswith("."):
            if item.is_dir():
                shutil.rmtree(item)
            elif item.exists():
                item.unlink()
    repacked_pt = repack_extracted_checkpoint(extracted, tmp_path / "repacked.pt")
    m_rep, _ = GbeByteSLM.from_checkpoint(repacked_pt, map_location="cpu")
    for (_, v1), (_, v2) in zip(m_dir.state_dict().items(), m_rep.state_dict().items()):
        assert torch.equal(v1, v2)

    # 3. Verifie que run_benchmark ne prepare aucun BPE inutile quand seul M3A est selectionne
    def _fake_prep(out_dir, target_fr_mb=0.1, target_yo_mb=0.1, target_fon_mb=0.1, seed=42, **kwargs):
        return tb.prepare_synthetic_trilingual_corpus(out_dir, target_mb=0.24, seed=seed)

    def _forbid_bpe(*args, **kwargs):
        raise AssertionError("train_bpe_tokenizer ne doit pas etre appele pour M3A seul")

    monkeypatch.setattr(tb, "prepare_african_trilingual_corpus", _fake_prep)
    monkeypatch.setattr(tb, "train_bpe_tokenizer", _forbid_bpe)

    out_lazy = tmp_path / "lazy_run"
    args_lazy = argparse.Namespace(
        task="african_trilingual",
        quick=False,
        wiki_only=False,
        device="cpu",
        out_dir=str(out_lazy),
        zip_path="",
        target_mb=0.2,
        target_fr_mb=0.1,
        target_yo_mb=0.1,
        target_fon_mb=0.1,
        max_bytes_seen=12_288,
        d_model=64,
        n_layers=2,
        n_heads=4,
        d_ff=128,
        seq_len=64,
        batch_size=4,
        grad_accum=2,
        bpe_vocab=256,
        pooling_mode="gated",
        unpool_k=4,
        local_window=16,
        boundary_dropout=0.15,
        grad_checkpoint=True,
        models="M3A_FaByte_Det",
        save_checkpoint_model="",
        checkpoint_path="",
        resume_checkpoint=str(extracted),
        resume_model="M3A_FaByte_Det",
        save_every_bytes=0,
        sampling_alpha=0.5,
        max_epochs_per_lang=3.5,
        best_checkpoint_path="",
        eval_best_checkpoint=False,
        eval_points=6,
        iso_params=True,
        time_match_bpe=False,
        lr=4e-4,
        seed=42,
    )
    res_lazy = run_benchmark(args_lazy)
    assert len(res_lazy["results"]) == 1
    assert res_lazy["results"][0]["prior_bytes_seen"] == 12345
    assert res_lazy["metadata"]["bpe_fertility"] == {}
    assert res_lazy["metadata"]["version"] == gbebyte.__version__

