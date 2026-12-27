"""Pipeline reproductible d'ablation Francais et Trilingue Africain (FR / Yoruba / Fongbe)."""

from __future__ import annotations

import argparse
import csv
import json
import math
import tempfile
import time
import zipfile
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from gbebyte.data import (
    BPEChunkDataset,
    ByteChunkDataset,
    encode_bin_with_bpe,
    prepare_african_trilingual_corpus,
    prepare_french_corpus,
    prepare_synthetic_french_corpus,
    prepare_synthetic_trilingual_corpus,
    train_bpe_tokenizer,
)
from gbebyte.metrics import (
    compute_bpb_from_ce,
    compute_byte_accent_metrics,
    inject_french_typo_noise,
    inject_multilingual_typo_noise,
)
from gbebyte.model import GbeByteConfig, GbeByteSLM, build_ablation_config, repack_extracted_checkpoint
from gbebyte.utf8_fa import bytes_to_text, text_to_bytes


MODEL_SPECS = [
    ("M0_BPE_Baseline", "bpe"),
    ("M1_Byte_Naive", "byte_naive"),
    ("M2_Byte_Patch_Flat", "byte_patch_flat"),
    ("M3A_FaByte_Det", "fabyte_det"),
    ("M3B_FaByte_Learned", "fabyte_learned"),
]


def _set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _cosine_lr(step: int, total_steps: int, base_lr: float, warmup_steps: int) -> float:
    if step < warmup_steps:
        return base_lr * float(step + 1) / float(max(1, warmup_steps))
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    return base_lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress))))


@torch.no_grad()
def _evaluate_byte_split(
    model: GbeByteSLM, loader: DataLoader, device: torch.device, max_batches: int = 80
) -> dict[str, float]:
    model.eval()
    all_logits: list[torch.Tensor] = []
    all_targets: list[torch.Tensor] = []
    comp_ratios: list[float] = []
    n_bytes = 0
    ce_nats = 0.0
    t0 = time.perf_counter()

    for b_idx, (x, y) in enumerate(loader):
        if b_idx >= max_batches:
            break
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        logits, aux = model(x, return_aux=True)
        loss_sum = F.cross_entropy(logits.reshape(-1, logits.size(-1)).float(), y.reshape(-1), reduction="sum")
        ce_nats += float(loss_sum.item())
        n_bytes += int(y.numel())
        comp_ratios.append(float(aux["compression_ratio"].item()))
        if b_idx < 16:
            all_logits.append(logits.cpu())
            all_targets.append(y.cpu())

    elapsed = max(time.perf_counter() - t0, 1e-6)
    stacked_l = torch.cat(all_logits, dim=0)
    stacked_y = torch.cat(all_targets, dim=0)
    accent = compute_byte_accent_metrics(stacked_l, stacked_y)
    return {
        "bpb": compute_bpb_from_ce(ce_nats, n_bytes),
        "ascii_bpb": accent["ascii_bpb"],
        "accented_byte_bpb": accent["accented_byte_bpb"],
        "continuation_bpb": accent["continuation_bpb"],
        "compression_ratio": float(np.mean(comp_ratios)) if comp_ratios else 1.0,
        "throughput_bytes_per_s": float(n_bytes) / elapsed,
    }


@torch.no_grad()
def _evaluate_bpe_split(
    model: GbeByteSLM,
    loader: DataLoader,
    device: torch.device,
    bytes_per_token: float,
    max_batches: int = 80,
) -> dict[str, float]:
    model.eval()
    ce_nats = 0.0
    n_tokens = 0
    t0 = time.perf_counter()
    for b_idx, (x, y) in enumerate(loader):
        if b_idx >= max_batches:
            break
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        logits = model(x)
        loss_sum = F.cross_entropy(logits.reshape(-1, logits.size(-1)).float(), y.reshape(-1), reduction="sum")
        ce_nats += float(loss_sum.item())
        n_tokens += int(y.numel())
    elapsed = max(time.perf_counter() - t0, 1e-6)
    est_bytes = max(int(round(n_tokens * bytes_per_token)), 1)
    return {
        "bpb": compute_bpb_from_ce(ce_nats, est_bytes),
        "ascii_bpb": float("nan"),
        "accented_byte_bpb": float("nan"),
        "continuation_bpb": float("nan"),
        "compression_ratio": float(bytes_per_token),
        "throughput_bytes_per_s": float(est_bytes) / elapsed,
    }


@torch.no_grad()
def _evaluate_noise_bpb(
    model: GbeByteSLM,
    test_text: str,
    noise_rate: float,
    seq_len: int,
    device: torch.device,
    tokenizer: Any | None = None,
    noise_fn: Callable[[str, float, int], str] = inject_french_typo_noise,
) -> float:
    model.eval()
    noisy_text = noise_fn(test_text, noise_rate, 42)
    noisy_bytes = noisy_text.encode("utf-8", errors="ignore")
    n_utf8_bytes = len(noisy_bytes)
    if n_utf8_bytes < 64:
        return float("nan")

    if tokenizer is not None:
        ids = tokenizer.encode(noisy_text).ids
    else:
        ids = list(noisy_bytes)

    arr = torch.tensor(ids, dtype=torch.long)
    ce_nats = 0.0
    evaluated_items = 0
    step_w = max(seq_len - 1, 32)
    for start in range(0, max(0, len(arr) - 2), step_w):
        chunk = arr[start : start + seq_len + 1]
        if len(chunk) < 8:
            continue
        x = chunk[:-1].unsqueeze(0).to(device)
        y = chunk[1:].unsqueeze(0).to(device)
        logits = model(x)
        ce_nats += float(
            F.cross_entropy(logits.reshape(-1, logits.size(-1)).float(), y.reshape(-1), reduction="sum").item()
        )
        evaluated_items += int(y.numel())

    if evaluated_items == 0:
        return float("nan")
    # Normalise au prorata exact des octets UTF-8 evalues
    frac = float(evaluated_items) / float(max(1, len(arr) - 1))
    eff_bytes = max(int(round(n_utf8_bytes * frac)), 1)
    return compute_bpb_from_ce(ce_nats, eff_bytes)


def _load_checkpoint_payload(resume_path: Path) -> dict[str, Any]:
    if resume_path.is_dir() or (resume_path.is_file() and resume_path.name == "data.pkl"):
        with tempfile.TemporaryDirectory() as td:
            repacked = repack_extracted_checkpoint(resume_path, Path(td) / "repacked.pt")
            return torch.load(repacked, map_location="cpu", weights_only=False)
    return torch.load(resume_path, map_location="cpu", weights_only=False)


def _peek_checkpoint_arch(resume_path: Path) -> str:
    payload = _load_checkpoint_payload(resume_path)
    return str(dict(payload.get("config", {})).get("arch_type", ""))


def _load_resume_checkpoint(
    model: GbeByteSLM, cfg: GbeByteConfig, resume_path: Path
) -> tuple[int, str]:
    """Charge les poids d'un checkpoint .pt/.zip ou dossier dezippe pour reprendre l'entrainement."""
    payload = _load_checkpoint_payload(resume_path)
    ckpt_cfg = dict(payload.get("config", {}))
    for key in ("arch_type", "d_model", "n_layers", "n_heads", "d_ff", "pooling_mode"):
        if ckpt_cfg.get(key) != getattr(cfg, key):
            raise ValueError(
                f"Incompatibilite checkpoint sur '{key}': attendu {getattr(cfg, key)}, recu {ckpt_cfg.get(key)}"
            )
    state = {k: (v.float() if v.is_floating_point() else v) for k, v in payload["state_dict"].items()}
    model.load_state_dict(state, strict=True)
    ckpt_summary = dict(payload.get("metadata", {}).get("summary", {}))
    prior_bytes = int(ckpt_summary.get("cumulative_bytes_seen", ckpt_summary.get("bytes_seen", 0)))
    return prior_bytes, str(resume_path)


def _train_single_model(
    model_name: str,
    arch_type: str,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    test_sample_text: str,
    cfg: GbeByteConfig,
    max_steps: int,
    lr: float,
    device: torch.device,
    tokenizer: Any | None = None,
    bytes_per_token: float = 1.0,
    val_bytes_per_token: float | None = None,
    test_bytes_per_token: float | None = None,
    grad_accum: int = 1,
    eval_seq_len: int = 512,
    max_wall_seconds: float | None = None,
    extra_test_loaders: dict[str, tuple[DataLoader, float]] | None = None,
    gen_prompts: list[tuple[str, str]] | None = None,
    noise_fn: Callable[[str, float, int], str] = inject_french_typo_noise,
    save_checkpoint_path: Path | None = None,
    checkpoint_meta: dict[str, Any] | None = None,
    resume_checkpoint_path: Path | None = None,
    save_every_bytes: int = 0,
    extra_val_loaders: dict[str, tuple[DataLoader, float]] | None = None,
    best_checkpoint_path: Path | None = None,
    eval_best_checkpoint: bool = False,
    eval_points: int = 10,
) -> tuple[dict[str, Any], list[dict[str, Any]], str]:
    val_bpt = float(val_bytes_per_token if val_bytes_per_token is not None else bytes_per_token)
    test_bpt = float(test_bytes_per_token if test_bytes_per_token is not None else bytes_per_token)
    model = GbeByteSLM(cfg)
    prior_bytes_seen = 0
    resumed_from = ""
    if resume_checkpoint_path is not None:
        prior_bytes_seen, resumed_from = _load_resume_checkpoint(model, cfg, resume_checkpoint_path)
    model = model.to(device)
    params = model.count_parameters()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.1)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    warmup = max(2, min(100, max_steps // 10))
    ratio_weight = 0.03 if arch_type == "fabyte_learned" else 0.0
    accum = max(1, int(grad_accum))

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    curves: list[dict[str, Any]] = []
    train_iter = iter(train_loader)
    t_start = time.perf_counter()
    bytes_seen = 0
    eval_every = max(4, max_steps // max(1, int(eval_points)))
    next_save_bytes = int(save_every_bytes) if (save_every_bytes > 0 and save_checkpoint_path is not None) else None
    best_val_score = float("inf")
    best_val_step = 0
    best_val_bytes_seen = 0
    best_val_per_lang: dict[str, float] = {}

    for step in range(max_steps):
        model.train()
        cur_lr = _cosine_lr(step, max_steps, lr, warmup)
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        optimizer.zero_grad(set_to_none=True)
        step_ce_nats = 0.0
        for _ in range(accum):
            try:
                x, y = next(train_iter)
            except StopIteration:
                train_iter = iter(train_loader)
                x, y = next(train_iter)

            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits, aux = model(x, return_aux=True)
                ce_loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)).float(), y.reshape(-1))
                loss = (ce_loss + ratio_weight * aux["ratio_loss"].float()) / float(accum)

            scaler.scale(loss).backward()
            step_ce_nats += float(ce_loss.item()) / float(accum)
            bytes_seen += int(round(y.numel() * bytes_per_token))

        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()

        elapsed_now = time.perf_counter() - t_start
        time_reached = max_wall_seconds is not None and elapsed_now >= max_wall_seconds

        if next_save_bytes is not None and bytes_seen >= next_save_bytes:
            assert save_checkpoint_path is not None
            partial_meta = dict(checkpoint_meta or {})
            partial_meta["summary"] = {
                "model": model_name,
                "arch_type": arch_type,
                "step": step + 1,
                "bytes_seen": bytes_seen,
                "prior_bytes_seen": prior_bytes_seen,
                "cumulative_bytes_seen": prior_bytes_seen + bytes_seen,
                "resumed_from": resumed_from,
            }
            model.save_checkpoint(save_checkpoint_path, dtype=torch.float16, metadata=partial_meta)
            while next_save_bytes <= bytes_seen:
                next_save_bytes += int(save_every_bytes)

        if (step + 1) % eval_every == 0 or (step + 1) == max_steps or time_reached:
            if arch_type == "bpe":
                val_m = _evaluate_bpe_split(model, val_loader, device, val_bpt, max_batches=25)
            else:
                val_m = _evaluate_byte_split(model, val_loader, device, max_batches=25)
            val_per_lang: dict[str, float] = {}
            if extra_val_loaders:
                for lk, (lv_loader, lv_bpt) in extra_val_loaders.items():
                    if arch_type == "bpe":
                        vm_l = _evaluate_bpe_split(model, lv_loader, device, lv_bpt, max_batches=20)
                    else:
                        vm_l = _evaluate_byte_split(model, lv_loader, device, max_batches=20)
                    val_per_lang[lk] = float(vm_l["bpb"])
            val_macro_bpb = float(np.mean(list(val_per_lang.values()))) if val_per_lang else float(val_m["bpb"])
            is_best = bool(val_macro_bpb < best_val_score)
            if is_best:
                best_val_score = val_macro_bpb
                best_val_step = step + 1
                best_val_bytes_seen = bytes_seen
                best_val_per_lang = dict(val_per_lang)
                if best_checkpoint_path is not None:
                    best_meta = dict(checkpoint_meta or {})
                    best_meta["summary"] = {
                        "model": model_name,
                        "arch_type": arch_type,
                        "step": best_val_step,
                        "bytes_seen": best_val_bytes_seen,
                        "prior_bytes_seen": prior_bytes_seen,
                        "cumulative_bytes_seen": prior_bytes_seen + best_val_bytes_seen,
                        "resumed_from": resumed_from,
                        "best_val_bpb": round(best_val_score, 4),
                        "val_per_lang": {k: round(v, 4) for k, v in best_val_per_lang.items()},
                    }
                    model.save_checkpoint(best_checkpoint_path, dtype=torch.float16, metadata=best_meta)

            train_bpb_now = step_ce_nats / math.log(2.0) * (1.0 / bytes_per_token if arch_type == "bpe" else 1.0)
            row: dict[str, Any] = {
                "model": model_name,
                "step": step + 1,
                "bytes_seen": bytes_seen,
                "train_bpb": train_bpb_now,
                "val_bpb": val_m["bpb"],
                "val_macro_bpb": val_macro_bpb,
                "compression_ratio": val_m["compression_ratio"],
                "is_best": int(is_best),
            }
            if extra_val_loaders:
                for lk in ("fr", "yo", "fon"):
                    row[f"val_{lk}_bpb"] = val_per_lang.get(lk, float("nan"))
            curves.append(row)
            lang_msg = (
                f" | FR={val_per_lang.get('fr', float('nan')):.4f} YO={val_per_lang.get('yo', float('nan')):.4f} FON={val_per_lang.get('fon', float('nan')):.4f}"
                if extra_val_loaders
                else ""
            )
            print(
                f"[{model_name}] step={step + 1}/{max_steps} bytes={bytes_seen} "
                f"train={train_bpb_now:.4f} val_macro={val_macro_bpb:.4f}{lang_msg}{' *BEST*' if is_best else ''}",
                flush=True,
            )
        if time_reached:
            break

    train_s = time.perf_counter() - t_start
    peak_vram = float(torch.cuda.max_memory_allocated(device) / (1024**2)) if device.type == "cuda" else 0.0

    if save_checkpoint_path is not None:
        last_meta = dict(checkpoint_meta or {})
        last_meta["summary"] = {
            "model": model_name,
            "arch_type": arch_type,
            "step": int(curves[-1]["step"]) if curves else max_steps,
            "bytes_seen": bytes_seen,
            "prior_bytes_seen": prior_bytes_seen,
            "cumulative_bytes_seen": prior_bytes_seen + bytes_seen,
            "resumed_from": resumed_from,
            "best_val_bpb": round(best_val_score, 4) if math.isfinite(best_val_score) else None,
            "best_val_step": best_val_step,
            "best_val_bytes_seen": best_val_bytes_seen,
            "evaluated_checkpoint": "last",
        }
        model.save_checkpoint(save_checkpoint_path, dtype=torch.float16, metadata=last_meta)

    evaluated_checkpoint = "last"
    if eval_best_checkpoint and best_checkpoint_path is not None and best_checkpoint_path.exists():
        best_payload = _load_checkpoint_payload(best_checkpoint_path)
        best_state = {k: (v.float() if v.is_floating_point() else v) for k, v in best_payload["state_dict"].items()}
        model.load_state_dict(best_state, strict=True)
        model.to(device)
        evaluated_checkpoint = "best_val"

    prompts = gen_prompts if gen_prompts is not None else [("FR", "La recherche scientifique")]
    gen_chunks: list[str] = []
    if arch_type == "bpe":
        test_m = _evaluate_bpe_split(model, test_loader, device, test_bpt, max_batches=80)
        for tag, ptxt in prompts:
            pids = tokenizer.encode(ptxt).ids[:12]
            if not pids:
                pids = [0]
            prompt_ids = torch.tensor([pids], dtype=torch.long, device=device)
            gen_ids = model.generate(prompt_ids, max_new_tokens=20, temperature=0.8, top_k=30)
            decoded = tokenizer.decode(gen_ids[0].tolist()).replace("\n", " ")[:120]
            gen_chunks.append(f"[{tag}] {decoded}" if len(prompts) > 1 else decoded)
    else:
        test_m = _evaluate_byte_split(model, test_loader, device, max_batches=80)
        for tag, ptxt in prompts:
            prompt_ids = torch.tensor([text_to_bytes(ptxt)], dtype=torch.long, device=device)
            gen_ids = model.generate(prompt_ids, max_new_tokens=56, temperature=0.8, top_k=40)
            decoded = bytes_to_text(gen_ids[0].tolist()).replace("\n", " ")[:120]
            gen_chunks.append(f"[{tag}] {decoded}" if len(prompts) > 1 else decoded)
    gen_text = " | ".join(gen_chunks)

    per_lang_bpbs: dict[str, float] = {}
    if extra_test_loaders:
        for lang_key, (lang_loader, lang_bpt) in extra_test_loaders.items():
            if arch_type == "bpe":
                lm = _evaluate_bpe_split(model, lang_loader, device, lang_bpt, max_batches=80)
            else:
                lm = _evaluate_byte_split(model, lang_loader, device, max_batches=80)
            per_lang_bpbs[lang_key] = lm["bpb"]

    noise5 = _evaluate_noise_bpb(
        model,
        test_sample_text,
        0.05,
        eval_seq_len,
        device,
        tokenizer=tokenizer if arch_type == "bpe" else None,
        noise_fn=noise_fn,
    )
    noise10 = _evaluate_noise_bpb(
        model,
        test_sample_text,
        0.10,
        eval_seq_len,
        device,
        tokenizer=tokenizer if arch_type == "bpe" else None,
        noise_fn=noise_fn,
    )

    final_test_bpb = (
        float(np.mean(list(per_lang_bpbs.values()))) if per_lang_bpbs else test_m["bpb"]
    )

    summary: dict[str, Any] = {
        "model": model_name,
        "arch_type": arch_type,
        "total_params": params["total_params"],
        "non_emb_params": params["non_emb_params"],
        "bytes_seen": bytes_seen,
        "prior_bytes_seen": prior_bytes_seen,
        "cumulative_bytes_seen": prior_bytes_seen + bytes_seen,
        "resumed_from": resumed_from,
        "train_seconds": round(train_s, 2),
        "peak_vram_mb": round(peak_vram, 1),
        "compression_ratio": round(test_m["compression_ratio"], 3),
        "val_bpb": round(curves[-1]["val_bpb"], 4),
        "best_val_bpb": round(best_val_score, 4) if math.isfinite(best_val_score) else "nan",
        "best_val_step": best_val_step,
        "best_val_bytes_seen": best_val_bytes_seen,
        "evaluated_checkpoint": evaluated_checkpoint,
        "test_bpb": round(final_test_bpb, 4),
    }
    if per_lang_bpbs:
        for lang_key in ("fr", "yo", "fon"):
            if lang_key in per_lang_bpbs:
                summary[f"test_{lang_key}_bpb"] = round(per_lang_bpbs[lang_key], 4)
    summary.update(
        {
            "ascii_bpb": round(test_m["ascii_bpb"], 4) if not math.isnan(test_m["ascii_bpb"]) else "nan",
            "accented_byte_bpb": (
                round(test_m["accented_byte_bpb"], 4) if not math.isnan(test_m["accented_byte_bpb"]) else "nan"
            ),
            "continuation_bpb": (
                round(test_m["continuation_bpb"], 4) if not math.isnan(test_m["continuation_bpb"]) else "nan"
            ),
            "noise_5pct_bpb": round(noise5, 4) if not math.isnan(noise5) else "nan",
            "noise_10pct_bpb": round(noise10, 4) if not math.isnan(noise10) else "nan",
            "throughput_bytes_per_s": round(test_m["throughput_bytes_per_s"], 1),
        }
    )
    if evaluated_checkpoint == "best_val" and best_checkpoint_path is not None:
        ckpt_meta = dict(checkpoint_meta or {})
        ckpt_meta["summary"] = dict(summary)
        model.save_checkpoint(best_checkpoint_path, dtype=torch.float16, metadata=ckpt_meta)
    elif save_checkpoint_path is not None:
        ckpt_meta = dict(checkpoint_meta or {})
        ckpt_meta["summary"] = dict(summary)
        model.save_checkpoint(save_checkpoint_path, dtype=torch.float16, metadata=ckpt_meta)
    return summary, curves, gen_text.replace("\n", " ")[:360]


def _save_plots(results: list[dict[str, Any]], out_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = [r["model"] for r in results]
    x = np.arange(len(names))

    # Figure 1 : Test BPB par langue (trilingue) ou Test propre vs Bruit 5%/10% (francais)
    fig, ax = plt.subplots(figsize=(11, 5.2))
    if "test_fr_bpb" in results[0]:
        w = 0.19
        fr_v = [float(r["test_fr_bpb"]) for r in results]
        yo_v = [float(r["test_yo_bpb"]) for r in results]
        fon_v = [float(r["test_fon_bpb"]) for r in results]
        mac_v = [float(r["test_bpb"]) for r in results]
        ax.bar(x - 1.5 * w, fr_v, width=w, label="Francais (BPB)")
        ax.bar(x - 0.5 * w, yo_v, width=w, label="Yoruba (BPB)")
        ax.bar(x + 0.5 * w, fon_v, width=w, label="Fongbe (BPB)")
        ax.bar(x + 1.5 * w, mac_v, width=w, label="Macro 3 langues (BPB)")
        ymax = max(fr_v + yo_v + fon_v + mac_v)
        if ymax > 0:
            ax.set_ylim(0, ymax * 1.25)
        ax.set_title("Ablation Trilingue (FR / Yoruba / Fongbe) : Bits-Per-Byte par langue")
    else:
        w = 0.25
        clean = [float(r["test_bpb"]) for r in results]
        n5 = [float(r["noise_5pct_bpb"]) if r["noise_5pct_bpb"] != "nan" else 0.0 for r in results]
        n10 = [float(r["noise_10pct_bpb"]) if r["noise_10pct_bpb"] != "nan" else 0.0 for r in results]
        ax.bar(x - w, clean, width=w, label="Test propre (BPB)")
        ax.bar(x, n5, width=w, label="Bruit 5% (BPB)")
        ax.bar(x + w, n10, width=w, label="Bruit 10% (BPB)")
        if n10 and max(n10) > 0:
            ax.set_ylim(0, max(n10) * 1.25)
        ax.set_title("Ablation Francais : Compression BPB et robustesse aux coquilles")

    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=20, ha="right")
    ax.set_ylabel("Bits-Per-Byte (plus bas = meilleur)")
    ax.legend(ncol=2 if "test_fr_bpb" in results[0] else 1)
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    fig.tight_layout()
    fig.savefig(out_dir / "fig1_bpb_and_noise.png", dpi=150)
    plt.close(fig)

    # Figure 2 : Debit (octets/s) et fidelite UTF-8
    fig2, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.0))
    tps = [float(r["throughput_bytes_per_s"]) for r in results]
    ax1.bar(x, tps, color="#2563eb")
    ax1.set_xticks(x)
    ax1.set_xticklabels(names, rotation=20, ha="right")
    ax1.set_ylabel("Octets / seconde (evaluation)")
    ax1.set_title("Debit d'inference")
    ax1.grid(axis="y", linestyle=":", alpha=0.5)

    byte_results = [r for r in results if r["accented_byte_bpb"] != "nan"]
    bx = np.arange(len(byte_results))
    bw = 0.36
    acc = [float(r["accented_byte_bpb"]) for r in byte_results]
    cont = [float(r["continuation_bpb"]) if r["continuation_bpb"] != "nan" else 0.0 for r in byte_results]
    ax2.bar(bx - bw / 2, acc, width=bw, color="#059669", label="Multi-octets >=128 (BPB)")
    ax2.bar(bx + bw / 2, cont, width=bw, color="#0284c7", label="Continuation 10xx (BPB)")
    ax2.set_xticks(bx)
    ax2.set_xticklabels([r["model"] for r in byte_results], rotation=20, ha="right")
    ax2.set_ylabel("Bits-Per-Byte (plus bas = meilleur)")
    ax2.set_title("Fidelite UTF-8 & octets de continuation")
    if acc and max(acc) > 0:
        ax2.set_ylim(0, max(acc) * 1.25)
    ax2.legend()
    ax2.grid(axis="y", linestyle=":", alpha=0.5)
    fig2.tight_layout()
    fig2.savefig(out_dir / "fig2_efficiency_and_accents.png", dpi=150)
    plt.close(fig2)


def _make_loader(
    ds: Any, batch_size: int, pin: bool, shuffle: bool = False
) -> DataLoader:
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, drop_last=False, pin_memory=pin)


def _safe_seq_len_for_file(path: Path, target_seq: int, is_npy: bool) -> int:
    if is_npy:
        n_items = int(len(np.load(str(path), mmap_mode="r")))
    else:
        n_items = int(path.stat().st_size)
    return min(target_seq, max(8, n_items - 2))


def run_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    """Execute le banc d'essai complet (french ou african_trilingual) et exporte CSV, PNG, MD, ZIP."""
    _set_seed(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data_dir = out_dir / "data_cache"

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    task = str(args.task)
    is_trilingual = task == "african_trilingual"

    if args.quick:
        if is_trilingual:
            corpus_stats = prepare_synthetic_trilingual_corpus(data_dir, target_mb=0.24, seed=args.seed)
        else:
            corpus_stats = prepare_synthetic_french_corpus(data_dir, target_mb=0.18, seed=args.seed)
        d_model, n_layers, n_heads, d_ff = 64, 2, 4, 128
        seq_len, batch_size, grad_accum, vocab_size, max_bytes_seen = 128, 4, 2, 512, 24_576
        iso_params = bool(args.iso_params)
        time_match_bpe = True
    else:
        if is_trilingual:
            corpus_stats = prepare_african_trilingual_corpus(
                data_dir,
                target_fr_mb=args.target_fr_mb,
                target_yo_mb=args.target_yo_mb,
                target_fon_mb=args.target_fon_mb,
                seed=args.seed,
                max_bytes_seen=int(args.max_bytes_seen),
                sampling_alpha=float(args.sampling_alpha),
                max_epochs_per_lang=float(args.max_epochs_per_lang),
            )
        else:
            corpus_stats = prepare_french_corpus(
                data_dir, target_mb=args.target_mb, mix_fineweb=not args.wiki_only, seed=args.seed
            )
        d_model, n_layers, n_heads, d_ff = args.d_model, args.n_layers, args.n_heads, args.d_ff
        seq_len, batch_size, grad_accum, vocab_size, max_bytes_seen = (
            args.seq_len,
            args.batch_size,
            args.grad_accum,
            args.bpe_vocab,
            args.max_bytes_seen,
        )
        iso_params = bool(args.iso_params)
        time_match_bpe = bool(args.time_match_bpe)

    pin = device.type == "cuda"
    byte_train_loader = _make_loader(ByteChunkDataset(data_dir / "train.bin", seq_len=seq_len), batch_size, pin, shuffle=True)
    byte_val_loader = _make_loader(
        ByteChunkDataset(data_dir / "val.bin", seq_len=_safe_seq_len_for_file(data_dir / "val.bin", seq_len, False)),
        batch_size,
        pin,
    )
    byte_test_loader = _make_loader(
        ByteChunkDataset(data_dir / "test.bin", seq_len=_safe_seq_len_for_file(data_dir / "test.bin", seq_len, False)),
        batch_size,
        pin,
    )

    byte_extra_tests: dict[str, tuple[DataLoader, float]] | None = None
    byte_extra_vals: dict[str, tuple[DataLoader, float]] | None = None
    gen_prompts: list[tuple[str, str]] | None = None
    noise_fn = inject_multilingual_typo_noise if is_trilingual else inject_french_typo_noise

    if is_trilingual:
        gen_prompts = [
            ("FR", "La recherche scientifique"),
            ("YO", "Ìmọ̀ sáyẹ́ǹsì àti"),
            ("FON", "Nǔkplɔ́nmɛ ɖò Benɛɛto"),
        ]
        byte_extra_tests = {}
        byte_extra_vals = {}
        sample_parts: list[str] = []
        for lk in ("fr", "yo", "fon"):
            p_bin = data_dir / f"test_{lk}.bin"
            ls = _safe_seq_len_for_file(p_bin, seq_len, False)
            byte_extra_tests[lk] = (_make_loader(ByteChunkDataset(p_bin, seq_len=ls), batch_size, pin), 1.0)
            v_bin = data_dir / f"val_{lk}.bin"
            if v_bin.exists():
                lsv = _safe_seq_len_for_file(v_bin, seq_len, False)
                byte_extra_vals[lk] = (_make_loader(ByteChunkDataset(v_bin, seq_len=lsv), batch_size, pin), 1.0)
            raw_lk = p_bin.read_bytes()
            sample_parts.append(raw_lk[: min(len(raw_lk), 30_000)].decode("utf-8", errors="ignore"))
        test_sample_text = "\n\n".join(sample_parts)
    else:
        test_raw = (data_dir / "test.bin").read_bytes()
        test_sample_text = test_raw[: min(len(test_raw), 120_000)].decode("utf-8", errors="ignore")

    def _prepare_bpe_bundle(tag: str, train_tok_src: Path) -> dict[str, Any]:
        tok = train_bpe_tokenizer(train_tok_src, data_dir / f"bpe_{tag}_tok.json", vocab_size=vocab_size)
        tr_npy = data_dir / f"train_bpe_{tag}.npy"
        va_npy = data_dir / f"val_bpe_{tag}.npy"
        te_npy = data_dir / f"test_bpe_{tag}.npy"
        tr_ids, tr_bytes = encode_bin_with_bpe(data_dir / "train.bin", tok, tr_npy)
        va_ids, va_bytes = encode_bin_with_bpe(data_dir / "val.bin", tok, va_npy)
        te_ids, te_bytes = encode_bin_with_bpe(data_dir / "test.bin", tok, te_npy)
        bpt_train = float(tr_bytes) / float(max(1, len(tr_ids)))
        bpt_val = float(va_bytes) / float(max(1, len(va_ids)))
        bpt_test = float(te_bytes) / float(max(1, len(te_ids)))
        bpe_seq = max(24, int(round(seq_len / max(1.2, bpt_train))))
        bpe_seq = _safe_seq_len_for_file(tr_npy, bpe_seq, True)

        bundle: dict[str, Any] = {
            "tok": tok,
            "bpt_train": bpt_train,
            "bpt_val": bpt_val,
            "bpt_test": bpt_test,
            "bpe_seq": bpe_seq,
            "train_loader": _make_loader(BPEChunkDataset(tr_npy, seq_len=bpe_seq), batch_size, pin, shuffle=True),
            "val_loader": _make_loader(
                BPEChunkDataset(va_npy, seq_len=_safe_seq_len_for_file(va_npy, bpe_seq, True)), batch_size, pin
            ),
            "test_loader": _make_loader(
                BPEChunkDataset(te_npy, seq_len=_safe_seq_len_for_file(te_npy, bpe_seq, True)), batch_size, pin
            ),
            "fertility": {
                "train": round(bpt_train, 4),
                "val": round(bpt_val, 4),
                "test": round(bpt_test, 4),
            },
            "extra_tests": None,
            "extra_vals": None,
        }
        if is_trilingual:
            extra_bpe: dict[str, tuple[DataLoader, float]] = {}
            extra_bpe_val: dict[str, tuple[DataLoader, float]] = {}
            for lk in ("fr", "yo", "fon"):
                l_npy = data_dir / f"test_{lk}_bpe_{tag}.npy"
                l_ids, l_bytes = encode_bin_with_bpe(data_dir / f"test_{lk}.bin", tok, l_npy)
                bpt_l = float(l_bytes) / float(max(1, len(l_ids)))
                l_seq = max(16, min(bpe_seq, int(round(seq_len / max(1.1, bpt_l)))))
                l_seq = _safe_seq_len_for_file(l_npy, l_seq, True)
                extra_bpe[lk] = (_make_loader(BPEChunkDataset(l_npy, seq_len=l_seq), batch_size, pin), bpt_l)
                bundle["fertility"][f"test_{lk}"] = round(bpt_l, 4)

                v_src = data_dir / f"val_{lk}.bin"
                if v_src.exists():
                    lv_npy = data_dir / f"val_{lk}_bpe_{tag}.npy"
                    lv_ids, lv_bytes = encode_bin_with_bpe(v_src, tok, lv_npy)
                    bpt_lv = float(lv_bytes) / float(max(1, len(lv_ids)))
                    lv_seq = max(16, min(bpe_seq, int(round(seq_len / max(1.1, bpt_lv)))))
                    lv_seq = _safe_seq_len_for_file(lv_npy, lv_seq, True)
                    extra_bpe_val[lk] = (_make_loader(BPEChunkDataset(lv_npy, seq_len=lv_seq), batch_size, pin), bpt_lv)
            bundle["extra_tests"] = extra_bpe
            bundle["extra_vals"] = extra_bpe_val or None
        return bundle

    if is_trilingual:
        run_plan = [
            ("M0_BPE_FR_Transfer", "bpe", "fr_transfer"),
            ("M0_BPE_Trilingual", "bpe", "trilingual"),
            ("M1_Byte_Naive", "byte_naive", None),
            ("M2_Byte_Patch_Flat", "byte_patch_flat", None),
            ("M3A_FaByte_Det", "fabyte_det", None),
            ("M3B_FaByte_Learned", "fabyte_learned", None),
        ]
    else:
        run_plan = [(m_name, a_type, "default" if a_type == "bpe" else None) for m_name, a_type in MODEL_SPECS]

    selected_raw = [m.strip() for m in str(args.models).split(",") if m.strip()]
    use_filter = len(selected_raw) > 0 and selected_raw != ["all"] and "all" not in selected_raw
    if use_filter:
        selected_set = set(selected_raw)
        run_plan = [item for item in run_plan if item[0] in selected_set]
        if not run_plan:
            raise ValueError(f"Aucun modele valide trouve dans --models='{args.models}'")

    tm_bundle_key = "trilingual" if is_trilingual else "default"
    tm_model_name = "M0_BPE_Tri_TimeMatched" if is_trilingual else "M0_BPE_TimeMatched"
    needed_bpe_keys = {bk for _, a_type, bk in run_plan if a_type == "bpe" and bk is not None}
    if time_match_bpe and any(m == "M3A_FaByte_Det" for m, _, _ in run_plan):
        needed_bpe_keys.add(tm_bundle_key)

    bpe_bundles: dict[str, Any] = {}
    if is_trilingual:
        if "fr_transfer" in needed_bpe_keys:
            bpe_bundles["fr_transfer"] = _prepare_bpe_bundle("fr_transfer", data_dir / "train_fr.bin")
        if "trilingual" in needed_bpe_keys:
            bpe_bundles["trilingual"] = _prepare_bpe_bundle("trilingual", data_dir / "train.bin")
    elif "default" in needed_bpe_keys:
        bpe_bundles["default"] = _prepare_bpe_bundle("default", data_dir / "train.bin")

    bpe_fertility_meta: dict[str, Any] = {k: v["fertility"] for k, v in bpe_bundles.items()}
    bytes_per_token = float(bpe_bundles[tm_bundle_key]["bpt_train"]) if tm_bundle_key in bpe_bundles else 1.0

    results: list[dict[str, Any]] = []
    all_curves: list[dict[str, Any]] = []
    generations: dict[str, str] = {}

    t_all = time.perf_counter()
    tm_b = bpe_bundles.get(tm_bundle_key)
    tm_ref_steps = (
        max(
            8,
            int(round(max_bytes_seen / max(1.0, grad_accum * batch_size * int(tm_b["bpe_seq"]) * float(tm_b["bpt_train"])))),
        )
        if tm_b is not None
        else 0
    )
    tm_ref_seconds = 1.0
    m3a_seconds = 1.0
    save_ckpt_model = str(args.save_checkpoint_model).strip()
    ckpt_out_path = Path(args.checkpoint_path) if str(args.checkpoint_path).strip() else None
    best_ckpt_out_path = Path(args.best_checkpoint_path) if str(args.best_checkpoint_path).strip() else None
    resume_ckpt_path = Path(args.resume_checkpoint) if str(args.resume_checkpoint).strip() else None
    resume_target_model = ""
    if resume_ckpt_path is not None:
        if not resume_ckpt_path.exists():
            raise FileNotFoundError(f"Checkpoint de reprise introuvable : {resume_ckpt_path}")
        resume_arch = _peek_checkpoint_arch(resume_ckpt_path)
        req_resume_model = str(args.resume_model).strip()
        plan_names = [m for m, _, _ in run_plan]
        if req_resume_model:
            if req_resume_model not in plan_names:
                raise ValueError(f"--resume-model='{req_resume_model}' absent de --models ({plan_names})")
            resume_target_model = req_resume_model
        elif len(run_plan) == 1:
            resume_target_model = run_plan[0][0]
        else:
            matches = [m for m, a, _ in run_plan if a == resume_arch]
            if len(matches) == 1:
                resume_target_model = matches[0]
            else:
                raise ValueError(
                    f"Precisez --resume-model pour lever l'ambiguite sur la reprise (arch={resume_arch}, plan={plan_names})"
                )

    for model_name, arch_type, bundle_key in run_plan:
        _set_seed(args.seed)
        if arch_type == "bpe":
            assert bundle_key is not None
            b = bpe_bundles[bundle_key]
            tok = b["tok"]
            bpt = float(b["bpt_train"])
            bpt_val = float(b["bpt_val"])
            bpt_test = float(b["bpt_test"])
            e_seq = int(b["bpe_seq"])
            tr_l, va_l, te_l = b["train_loader"], b["val_loader"], b["test_loader"]
            ex_tests = b["extra_tests"]
            ex_vals = b["extra_vals"]
            cfg_vocab = tok.get_vocab_size()
            cfg_max_seq = max(2048, e_seq * 2)
            steps = max(8, int(round(max_bytes_seen / max(1.0, grad_accum * batch_size * e_seq * bpt))))
            if bundle_key == tm_bundle_key:
                tm_ref_steps = steps
        else:
            tok = None
            bpt = 1.0
            bpt_val = 1.0
            bpt_test = 1.0
            e_seq = seq_len
            tr_l, va_l, te_l = byte_train_loader, byte_val_loader, byte_test_loader
            ex_tests = byte_extra_tests
            ex_vals = byte_extra_vals
            cfg_vocab = 256
            cfg_max_seq = max(2048, seq_len * 2)
            steps = max(8, int(round(max_bytes_seen / float(grad_accum * batch_size * seq_len))))

        cfg = build_ablation_config(
            arch_type=arch_type,
            vocab_size=cfg_vocab,
            d_model=d_model,
            n_layers=n_layers,
            n_heads=n_heads,
            d_ff=d_ff,
            max_seq_len=cfg_max_seq,
            local_window_size=args.local_window,
            boundary_dropout=args.boundary_dropout,
            pooling_mode=args.pooling_mode,
            unpool_k=args.unpool_k,
            grad_checkpoint=bool(args.grad_checkpoint),
            iso_params=iso_params,
        )
        should_save_ckpt = ckpt_out_path is not None and (save_ckpt_model == model_name)
        should_save_best = best_ckpt_out_path is not None and (
            save_ckpt_model == model_name or (not save_ckpt_model and len(run_plan) == 1)
        )
        should_resume_ckpt = resume_ckpt_path is not None and (resume_target_model == model_name)
        summary, curves, gen_sample = _train_single_model(
            model_name=model_name,
            arch_type=arch_type,
            train_loader=tr_l,
            val_loader=va_l,
            test_loader=te_l,
            test_sample_text=test_sample_text,
            cfg=cfg,
            max_steps=steps,
            lr=args.lr,
            device=device,
            tokenizer=tok,
            bytes_per_token=bpt,
            val_bytes_per_token=bpt_val,
            test_bytes_per_token=bpt_test,
            grad_accum=grad_accum,
            eval_seq_len=e_seq,
            extra_test_loaders=ex_tests,
            extra_val_loaders=ex_vals,
            gen_prompts=gen_prompts,
            noise_fn=noise_fn,
            save_checkpoint_path=ckpt_out_path if should_save_ckpt else None,
            checkpoint_meta={"task": task, "source": corpus_stats.get("source"), "seed": args.seed},
            resume_checkpoint_path=resume_ckpt_path if should_resume_ckpt else None,
            save_every_bytes=int(args.save_every_bytes),
            best_checkpoint_path=best_ckpt_out_path if should_save_best else None,
            eval_best_checkpoint=bool(args.eval_best_checkpoint) and should_save_best,
            eval_points=int(args.eval_points),
        )
        if bundle_key == tm_bundle_key:
            tm_ref_seconds = float(summary["train_seconds"])
        elif model_name == "M3A_FaByte_Det":
            m3a_seconds = float(summary["train_seconds"])

        results.append(summary)
        all_curves.extend(curves)
        generations[model_name] = gen_sample

        if time_match_bpe and model_name == "M3A_FaByte_Det":
            _set_seed(args.seed)
            b = bpe_bundles[tm_bundle_key]
            tok = b["tok"]
            bpt = float(b["bpt_train"])
            e_seq = int(b["bpe_seq"])
            tm_cfg = build_ablation_config(
                arch_type="bpe",
                vocab_size=tok.get_vocab_size(),
                d_model=d_model,
                n_layers=n_layers,
                n_heads=n_heads,
                d_ff=d_ff,
                max_seq_len=max(2048, e_seq * 2),
                local_window_size=args.local_window,
                boundary_dropout=args.boundary_dropout,
                pooling_mode=args.pooling_mode,
                unpool_k=args.unpool_k,
                grad_checkpoint=bool(args.grad_checkpoint),
                iso_params=iso_params,
            )
            est_steps = max(tm_ref_steps, int(round(tm_ref_steps * (m3a_seconds / max(tm_ref_seconds, 0.05)) * 1.25)))
            tm_summary, tm_curves, tm_gen = _train_single_model(
                model_name=tm_model_name,
                arch_type="bpe",
                train_loader=b["train_loader"],
                val_loader=b["val_loader"],
                test_loader=b["test_loader"],
                test_sample_text=test_sample_text,
                cfg=tm_cfg,
                max_steps=est_steps,
                lr=args.lr,
                device=device,
                tokenizer=tok,
                bytes_per_token=bpt,
                val_bytes_per_token=float(b["bpt_val"]),
                test_bytes_per_token=float(b["bpt_test"]),
                grad_accum=grad_accum,
                eval_seq_len=e_seq,
                max_wall_seconds=m3a_seconds,
                extra_test_loaders=b["extra_tests"],
                extra_val_loaders=b["extra_vals"],
                gen_prompts=gen_prompts,
                noise_fn=noise_fn,
                eval_points=int(args.eval_points),
            )
            results.append(tm_summary)
            all_curves.extend(tm_curves)
            generations[tm_model_name] = tm_gen

    total_seconds = round(time.perf_counter() - t_all, 2)
    meta = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "version": "0.7.0",
        "task": task,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "quick_mode": bool(args.quick),
        "corpus": corpus_stats,
        "bytes_per_bpe_token": round(bytes_per_token, 4),
        "bpe_fertility": bpe_fertility_meta,
        "d_model": d_model,
        "n_layers": n_layers,
        "n_heads": args.n_heads,
        "d_ff": d_ff,
        "bpe_vocab": vocab_size,
        "seq_len": seq_len,
        "batch_size": batch_size,
        "grad_accum": grad_accum,
        "iso_params": iso_params,
        "pooling_mode": args.pooling_mode,
        "unpool_k": args.unpool_k,
        "local_window_size": args.local_window,
        "boundary_dropout": args.boundary_dropout,
        "grad_checkpoint": bool(args.grad_checkpoint),
        "sampling_alpha": float(args.sampling_alpha),
        "max_epochs_per_lang": float(args.max_epochs_per_lang),
        "eval_points": int(args.eval_points),
        "eval_best_checkpoint": bool(args.eval_best_checkpoint),
        "models_selected": [r["model"] for r in results],
        "resume_checkpoint": str(resume_ckpt_path) if resume_ckpt_path is not None else "",
        "resume_model": resume_target_model,
        "save_every_bytes": int(args.save_every_bytes),
        "checkpoint_path": str(ckpt_out_path) if ckpt_out_path is not None and ckpt_out_path.exists() else "",
        "best_checkpoint_path": (
            str(best_ckpt_out_path) if best_ckpt_out_path is not None and best_ckpt_out_path.exists() else ""
        ),
        "time_match_bpe": time_match_bpe,
        "max_bytes_seen_target": max_bytes_seen,
        "total_seconds": total_seconds,
    }
    (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    with (out_dir / "ablation_results.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)

    with (out_dir / "training_curves.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_curves[0].keys()))
        writer.writeheader()
        writer.writerows(all_curves)

    _save_plots(results, out_dir)

    title_tag = "Trilingue Africain FR/YO/FON" if is_trilingual else "Francais sans tokeniseur"
    lines = [
        f"# Rapport d'ablation GbeByte v0.7 ({title_tag} - pooling={args.pooling_mode}, d={d_model}, L={n_layers})",
        "",
        f"- Date : {meta['timestamp']} | Device : {meta['gpu_name']} | Duree : {total_seconds} s",
        f"- Corpus : {corpus_stats.get('source')} (Train: {corpus_stats.get('train_bytes')} octets, Val: {corpus_stats.get('val_bytes')}, Test: {corpus_stats.get('test_bytes')})",
        f"- Configuration : seq_len={seq_len}, batch={batch_size}x{grad_accum}, iso_params={iso_params}, pooling={args.pooling_mode}, unpool_k={args.unpool_k}, window={args.local_window}, boundary_dropout={args.boundary_dropout}, grad_checkpoint={bool(args.grad_checkpoint)}",
        f"- Fertilite BPE : {json.dumps(bpe_fertility_meta)}",
        "",
    ]
    if is_trilingual:
        lines.extend(
            [
                "| Modele | Params Total | Hors Emb. | Comp. | Val BPB | Macro BPB | FR BPB | YO BPB | FON BPB | Accent BPB | Cont. BPB | Bruit 5% BPB | Octets/s | Temps (s) | VRAM (Mo) |",
                "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
            ]
        )
        for r in results:
            lines.append(
                f"| {r['model']} | {r['total_params']} | {r['non_emb_params']} | {r['compression_ratio']} | "
                f"{r['val_bpb']} | {r['test_bpb']} | {r['test_fr_bpb']} | {r['test_yo_bpb']} | {r['test_fon_bpb']} | "
                f"{r['accented_byte_bpb']} | {r['continuation_bpb']} | {r['noise_5pct_bpb']} | "
                f"{r['throughput_bytes_per_s']} | {r['train_seconds']} | {r['peak_vram_mb']} |"
            )
    else:
        lines.extend(
            [
                "| Modele | Params Total | Hors Emb. | Compression | Val BPB | Test BPB | Accent BPB | Continuation BPB | Bruit 5% BPB | Bruit 10% BPB | Octets/s | Temps (s) | VRAM (Mo) |",
                "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
            ]
        )
        for r in results:
            lines.append(
                f"| {r['model']} | {r['total_params']} | {r['non_emb_params']} | {r['compression_ratio']} | "
                f"{r['val_bpb']} | {r['test_bpb']} | {r['accented_byte_bpb']} | {r['continuation_bpb']} | {r['noise_5pct_bpb']} | "
                f"{r['noise_10pct_bpb']} | {r['throughput_bytes_per_s']} | {r['train_seconds']} | {r['peak_vram_mb']} |"
            )
    lines.extend(["", "## Echantillons de generation libre", ""])
    for m_name, txt in generations.items():
        lines.append(f"- **{m_name}** : `{txt}`")

    (out_dir / "summary_report.md").write_text("\n".join(lines), encoding="utf-8")

    if args.zip_path:
        zp = Path(args.zip_path)
        zp.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zp, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for item in out_dir.iterdir():
                if item.is_file():
                    zf.write(item, arcname=item.name)

    return {"metadata": meta, "results": results}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Benchmark ablation et reprise equilibree GbeByte v0.7 (50M, FR & Trilingue)")
    p.add_argument("--task", type=str, default="french", choices=["french", "african_trilingual"])
    p.add_argument("--quick", action="store_true", help="Mode rapide CPU sur corpus synthetique")
    p.add_argument("--wiki-only", action="store_true", help="Desactive FineWeb-2 et utilise uniquement Wikipedia FR")
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument("--out-dir", type=str, default="results_gbebyte")
    p.add_argument("--zip-path", type=str, default="")
    p.add_argument("--target-mb", type=float, default=100.0)
    p.add_argument("--target-fr-mb", type=float, default=24.0)
    p.add_argument("--target-yo-mb", type=float, default=24.0)
    p.add_argument("--target-fon-mb", type=float, default=12.0)
    p.add_argument("--max-bytes-seen", type=int, default=48_000_000)
    p.add_argument("--d-model", type=int, default=384)
    p.add_argument("--n-layers", type=int, default=6)
    p.add_argument("--n-heads", type=int, default=6)
    p.add_argument("--d-ff", type=int, default=1024)
    p.add_argument("--seq-len", type=int, default=1024)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--bpe-vocab", type=int, default=8192)
    p.add_argument("--pooling-mode", type=str, default="mean", choices=["mean", "gated", "cross_attn"])
    p.add_argument("--unpool-k", type=int, default=4)
    p.add_argument("--local-window", type=int, default=32)
    p.add_argument("--boundary-dropout", type=float, default=0.15)
    p.add_argument("--grad-checkpoint", action="store_true", help="Active gradient checkpointing sur le tronc Transformer")
    p.add_argument("--models", type=str, default="all", help="Liste separee par virgules ou 'all'")
    p.add_argument("--save-checkpoint-model", type=str, default="", help="Nom du modele dont exporter le .pt FP16")
    p.add_argument("--checkpoint-path", type=str, default="", help="Chemin du fichier checkpoint .pt a sauvegarder")
    p.add_argument("--resume-checkpoint", type=str, default="", help="Chemin du checkpoint .pt a charger pour reprise")
    p.add_argument("--resume-model", type=str, default="", help="Nom exact du modele reprenant le checkpoint")
    p.add_argument("--save-every-bytes", type=int, default=0, help="Sauvegarde periodique FP16 tous les N octets (si > 0)")
    p.add_argument("--sampling-alpha", type=float, default=0.5, help="Exposant de temperature sampling multilingue")
    p.add_argument("--max-epochs-per-lang", type=float, default=3.5, help="Plafond strict d'epoques par langue sur Train")
    p.add_argument("--best-checkpoint-path", type=str, default="", help="Chemin du checkpoint best_val.pt FP16")
    p.add_argument("--eval-best-checkpoint", action="store_true", help="Evalue et genere depuis best_val.pt")
    p.add_argument("--eval-points", type=int, default=10, help="Nombre de points de courbe de validation")
    p.add_argument("--iso-params", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--time-match-bpe", action="store_true", help="Ajoute un run M0_BPE a temps GPU egal a M3A")
    p.add_argument("--lr", type=float, default=4e-4)
    p.add_argument("--seed", type=int, default=42)
    return p


def main() -> None:
    args = build_parser().parse_args()
    run_benchmark(args)


if __name__ == "__main__":
    main()
