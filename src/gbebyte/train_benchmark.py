"""Pipeline reproductible d'ablation Francais (M0_BPE vs M1 vs M2 vs M3A vs M3B)."""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from gbebyte.data import (
    BPEChunkDataset,
    ByteChunkDataset,
    encode_bin_with_bpe,
    prepare_french_corpus,
    prepare_synthetic_french_corpus,
    train_bpe_tokenizer,
)
from gbebyte.metrics import (
    compute_bpb_from_ce,
    compute_byte_accent_metrics,
    inject_french_typo_noise,
)
from gbebyte.model import GbeByteConfig, GbeByteSLM, build_ablation_config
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
) -> float:
    model.eval()
    noisy_text = inject_french_typo_noise(test_text, noise_rate=noise_rate, seed=42)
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
    grad_accum: int = 1,
    eval_seq_len: int = 512,
    max_wall_seconds: float | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]], str]:
    model = GbeByteSLM(cfg).to(device)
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
    eval_every = max(4, max_steps // 6)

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

        if (step + 1) % eval_every == 0 or (step + 1) == max_steps or time_reached:
            if arch_type == "bpe":
                val_m = _evaluate_bpe_split(model, val_loader, device, bytes_per_token, max_batches=25)
            else:
                val_m = _evaluate_byte_split(model, val_loader, device, max_batches=25)
            curves.append(
                {
                    "model": model_name,
                    "step": step + 1,
                    "bytes_seen": bytes_seen,
                    "train_bpb": step_ce_nats / math.log(2.0) * (1.0 / bytes_per_token if arch_type == "bpe" else 1.0),
                    "val_bpb": val_m["bpb"],
                    "compression_ratio": val_m["compression_ratio"],
                }
            )
        if time_reached:
            break

    train_s = time.perf_counter() - t_start
    peak_vram = float(torch.cuda.max_memory_allocated(device) / (1024**2)) if device.type == "cuda" else 0.0

    if arch_type == "bpe":
        test_m = _evaluate_bpe_split(model, test_loader, device, bytes_per_token, max_batches=80)
        prompt_ids = torch.tensor([tokenizer.encode("La recherche scientifique").ids[:8]], dtype=torch.long, device=device)
        gen_ids = model.generate(prompt_ids, max_new_tokens=24, temperature=0.8, top_k=30)
        gen_text = tokenizer.decode(gen_ids[0].tolist())
    else:
        test_m = _evaluate_byte_split(model, test_loader, device, max_batches=80)
        prompt_ids = torch.tensor([text_to_bytes("La recherche scientifique")], dtype=torch.long, device=device)
        gen_ids = model.generate(prompt_ids, max_new_tokens=64, temperature=0.8, top_k=40)
        gen_text = bytes_to_text(gen_ids[0].tolist())

    noise5 = _evaluate_noise_bpb(model, test_sample_text, 0.05, eval_seq_len, device, tokenizer=tokenizer if arch_type == "bpe" else None)
    noise10 = _evaluate_noise_bpb(model, test_sample_text, 0.10, eval_seq_len, device, tokenizer=tokenizer if arch_type == "bpe" else None)

    summary = {
        "model": model_name,
        "arch_type": arch_type,
        "total_params": params["total_params"],
        "non_emb_params": params["non_emb_params"],
        "bytes_seen": bytes_seen,
        "train_seconds": round(train_s, 2),
        "peak_vram_mb": round(peak_vram, 1),
        "compression_ratio": round(test_m["compression_ratio"], 3),
        "val_bpb": round(curves[-1]["val_bpb"], 4),
        "test_bpb": round(test_m["bpb"], 4),
        "ascii_bpb": round(test_m["ascii_bpb"], 4) if not math.isnan(test_m["ascii_bpb"]) else "nan",
        "accented_byte_bpb": round(test_m["accented_byte_bpb"], 4) if not math.isnan(test_m["accented_byte_bpb"]) else "nan",
        "continuation_bpb": round(test_m["continuation_bpb"], 4) if not math.isnan(test_m["continuation_bpb"]) else "nan",
        "noise_5pct_bpb": round(noise5, 4) if not math.isnan(noise5) else "nan",
        "noise_10pct_bpb": round(noise10, 4) if not math.isnan(noise10) else "nan",
        "throughput_bytes_per_s": round(test_m["throughput_bytes_per_s"], 1),
    }
    return summary, curves, gen_text.replace("\n", " ")[:180]


def _save_plots(results: list[dict[str, Any]], out_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = [r["model"] for r in results]
    x = np.arange(len(names))

    # Figure 1 : Test BPB propre vs Bruit 5% et 10%
    fig, ax = plt.subplots(figsize=(10, 5))
    w = 0.25
    clean = [float(r["test_bpb"]) for r in results]
    n5 = [float(r["noise_5pct_bpb"]) if r["noise_5pct_bpb"] != "nan" else 0.0 for r in results]
    n10 = [float(r["noise_10pct_bpb"]) if r["noise_10pct_bpb"] != "nan" else 0.0 for r in results]
    ax.bar(x - w, clean, width=w, label="Test propre (BPB)")
    ax.bar(x, n5, width=w, label="Bruit 5% (BPB)")
    ax.bar(x + w, n10, width=w, label="Bruit 10% (BPB)")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=15, ha="right")
    ax.set_ylabel("Bits-Per-Byte (plus bas = meilleur)")
    ax.set_title("Ablation Francais : Compression BPB et robustesse aux coquilles")
    if n10 and max(n10) > 0:
        ax.set_ylim(0, max(n10) * 1.25)
    ax.legend()
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    fig.tight_layout()
    fig.savefig(out_dir / "fig1_bpb_and_noise.png", dpi=150)
    plt.close(fig)

    # Figure 2 : Debit (octets/s) et compression
    fig2, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))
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


def run_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    """Execute le banc d'essai complet (ou --quick) et exporte CSV, PNG, Markdown et ZIP."""
    _set_seed(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data_dir = out_dir / "data_cache"

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    if args.quick:
        corpus_stats = prepare_synthetic_french_corpus(data_dir, target_mb=0.18, seed=args.seed)
        d_model, n_layers, n_heads, d_ff = 64, 2, 4, 128
        seq_len, batch_size, grad_accum, vocab_size, max_bytes_seen = 128, 4, 2, 512, 24_576
        iso_params = bool(args.iso_params)
        time_match_bpe = True
    else:
        corpus_stats = prepare_french_corpus(data_dir, target_mb=args.target_mb, mix_fineweb=not args.wiki_only, seed=args.seed)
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

    tok = train_bpe_tokenizer(data_dir / "train.bin", data_dir / "bpe_tok.json", vocab_size=vocab_size)
    bpe_train_ids, train_raw_bytes = encode_bin_with_bpe(data_dir / "train.bin", tok, data_dir / "train_bpe.npy")
    encode_bin_with_bpe(data_dir / "val.bin", tok, data_dir / "val_bpe.npy")
    encode_bin_with_bpe(data_dir / "test.bin", tok, data_dir / "test_bpe.npy")
    bytes_per_token = float(train_raw_bytes) / float(max(1, len(bpe_train_ids)))

    test_raw = (data_dir / "test.bin").read_bytes()
    test_sample_text = test_raw[: min(len(test_raw), 120_000)].decode("utf-8", errors="ignore")

    byte_train_ds = ByteChunkDataset(data_dir / "train.bin", seq_len=seq_len)
    byte_val_ds = ByteChunkDataset(data_dir / "val.bin", seq_len=seq_len)
    byte_test_ds = ByteChunkDataset(data_dir / "test.bin", seq_len=seq_len)

    bpe_seq = max(32, int(round(seq_len / max(1.2, bytes_per_token))))
    bpe_train_ds = BPEChunkDataset(data_dir / "train_bpe.npy", seq_len=bpe_seq)
    bpe_val_ds = BPEChunkDataset(data_dir / "val_bpe.npy", seq_len=bpe_seq)
    bpe_test_ds = BPEChunkDataset(data_dir / "test_bpe.npy", seq_len=bpe_seq)

    pin = device.type == "cuda"
    byte_train_loader = DataLoader(byte_train_ds, batch_size=batch_size, shuffle=True, drop_last=False, pin_memory=pin)
    byte_val_loader = DataLoader(byte_val_ds, batch_size=batch_size, shuffle=False, drop_last=False, pin_memory=pin)
    byte_test_loader = DataLoader(byte_test_ds, batch_size=batch_size, shuffle=False, drop_last=False, pin_memory=pin)

    bpe_train_loader = DataLoader(bpe_train_ds, batch_size=batch_size, shuffle=True, drop_last=False, pin_memory=pin)
    bpe_val_loader = DataLoader(bpe_val_ds, batch_size=batch_size, shuffle=False, drop_last=False, pin_memory=pin)
    bpe_test_loader = DataLoader(bpe_test_ds, batch_size=batch_size, shuffle=False, drop_last=False, pin_memory=pin)

    results: list[dict[str, Any]] = []
    all_curves: list[dict[str, Any]] = []
    generations: dict[str, str] = {}

    t_all = time.perf_counter()
    m0_steps = 8
    m0_seconds = 1.0
    m3a_seconds = 1.0

    for model_name, arch_type in MODEL_SPECS:
        _set_seed(args.seed)
        cfg = build_ablation_config(
            arch_type=arch_type,
            vocab_size=tok.get_vocab_size(),
            d_model=d_model,
            n_layers=n_layers,
            n_heads=n_heads,
            d_ff=d_ff,
            max_seq_len=max(2048, seq_len * 2),
            local_window_size=args.local_window,
            boundary_dropout=args.boundary_dropout,
            pooling_mode=args.pooling_mode,
            unpool_k=args.unpool_k,
            iso_params=iso_params,
        )
        if arch_type == "bpe":
            steps = max(8, int(round(max_bytes_seen / max(1.0, grad_accum * batch_size * bpe_seq * bytes_per_token))))
            m0_steps = steps
            tr_l, va_l, te_l = bpe_train_loader, bpe_val_loader, bpe_test_loader
            bpt = bytes_per_token
            e_seq = bpe_seq
        else:
            steps = max(8, int(round(max_bytes_seen / float(grad_accum * batch_size * seq_len))))
            tr_l, va_l, te_l = byte_train_loader, byte_val_loader, byte_test_loader
            bpt = 1.0
            e_seq = seq_len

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
            grad_accum=grad_accum,
            eval_seq_len=e_seq,
        )
        if model_name == "M0_BPE_Baseline":
            m0_seconds = float(summary["train_seconds"])
        elif model_name == "M3A_FaByte_Det":
            m3a_seconds = float(summary["train_seconds"])

        results.append(summary)
        all_curves.extend(curves)
        generations[model_name] = gen_sample

        if time_match_bpe and model_name == "M3A_FaByte_Det":
            _set_seed(args.seed)
            tm_cfg = build_ablation_config(
                arch_type="bpe",
                vocab_size=tok.get_vocab_size(),
                d_model=d_model,
                n_layers=n_layers,
                n_heads=n_heads,
                d_ff=d_ff,
                max_seq_len=max(2048, bpe_seq * 2),
                local_window_size=args.local_window,
                boundary_dropout=args.boundary_dropout,
                pooling_mode=args.pooling_mode,
                unpool_k=args.unpool_k,
                iso_params=iso_params,
            )
            est_steps = max(m0_steps, int(round(m0_steps * (m3a_seconds / max(m0_seconds, 0.05)) * 1.25)))
            tm_summary, tm_curves, tm_gen = _train_single_model(
                model_name="M0_BPE_TimeMatched",
                arch_type="bpe",
                train_loader=bpe_train_loader,
                val_loader=bpe_val_loader,
                test_loader=bpe_test_loader,
                test_sample_text=test_sample_text,
                cfg=tm_cfg,
                max_steps=est_steps,
                lr=args.lr,
                device=device,
                tokenizer=tok,
                bytes_per_token=bytes_per_token,
                grad_accum=grad_accum,
                eval_seq_len=bpe_seq,
                max_wall_seconds=m3a_seconds,
            )
            results.append(tm_summary)
            all_curves.extend(tm_curves)
            generations["M0_BPE_TimeMatched"] = tm_gen

    total_seconds = round(time.perf_counter() - t_all, 2)
    meta = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "version": "0.3.0",
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "quick_mode": bool(args.quick),
        "corpus": corpus_stats,
        "bytes_per_bpe_token": round(bytes_per_token, 4),
        "d_model": d_model,
        "n_layers": n_layers,
        "seq_len": seq_len,
        "batch_size": batch_size,
        "grad_accum": grad_accum,
        "iso_params": iso_params,
        "pooling_mode": args.pooling_mode,
        "unpool_k": args.unpool_k,
        "local_window_size": args.local_window,
        "boundary_dropout": args.boundary_dropout,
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

    lines = [
        f"# Rapport d'ablation GbeByte v0.3 (Francais sans tokeniseur - pooling={args.pooling_mode}, unpool_k={args.unpool_k})",
        "",
        f"- Date : {meta['timestamp']} | Device : {meta['gpu_name']} | Duree : {total_seconds} s",
        f"- Corpus : {corpus_stats.get('source')} (Train: {corpus_stats.get('train_bytes')} octets, Val: {corpus_stats.get('val_bytes')}, Test: {corpus_stats.get('test_bytes')})",
        f"- Configuration : seq_len={seq_len}, batch={batch_size}x{grad_accum}, iso_params={iso_params}, pooling={args.pooling_mode}, unpool_k={args.unpool_k}, window={args.local_window}, boundary_dropout={args.boundary_dropout}",
        f"- Ratio moyen BPE : {bytes_per_token:.3f} octets UTF-8 / token",
        "",
        "| Modele | Params Total | Hors Emb. | Compression | Val BPB | Test BPB | Accent BPB | Continuation BPB | Bruit 5% BPB | Bruit 10% BPB | Octets/s | Temps (s) | VRAM (Mo) |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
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
    p = argparse.ArgumentParser(description="Benchmark ablation GbeByte v0.3")
    p.add_argument("--quick", action="store_true", help="Mode rapide CPU sur corpus synthetique")
    p.add_argument("--wiki-only", action="store_true", help="Desactive FineWeb-2 et utilise uniquement Wikipedia FR")
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument("--out-dir", type=str, default="results_gbebyte")
    p.add_argument("--zip-path", type=str, default="")
    p.add_argument("--target-mb", type=float, default=100.0)
    p.add_argument("--max-bytes-seen", type=int, default=48_000_000)
    p.add_argument("--d-model", type=int, default=384)
    p.add_argument("--n-layers", type=int, default=6)
    p.add_argument("--n-heads", type=int, default=6)
    p.add_argument("--d-ff", type=int, default=1024)
    p.add_argument("--seq-len", type=int, default=1024)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--bpe-vocab", type=int, default=8192)
    p.add_argument("--pooling-mode", type=str, default="cross_attn", choices=["cross_attn", "mean"])
    p.add_argument("--unpool-k", type=int, default=4)
    p.add_argument("--local-window", type=int, default=32)
    p.add_argument("--boundary-dropout", type=float, default=0.15)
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
