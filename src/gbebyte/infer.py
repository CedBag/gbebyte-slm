"""Inference locale rapide sur checkpoint GbeByte (.pt) en Francais, Yoruba et Fongbe."""

from __future__ import annotations

import argparse
import sys
import time

import torch

from gbebyte.model import GbeByteSLM
from gbebyte.utf8_fa import bytes_to_text, text_to_bytes


def generate_from_checkpoint(
    checkpoint_path: str,
    prompt: str,
    max_new_bytes: int = 120,
    temperature: float = 0.8,
    top_k: int = 40,
    device: str = "auto",
    use_cache: bool = True,
    return_stats: bool = False,
) -> str | tuple[str, dict[str, float]]:
    if device == "auto":
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        dev = torch.device(device)

    t_load0 = time.perf_counter()
    model, _ = GbeByteSLM.from_checkpoint(checkpoint_path, map_location=dev)
    load_s = time.perf_counter() - t_load0
    if model.config.arch_type == "bpe":
        raise ValueError("gbebyte.infer supporte les modeles sans tokeniseur (octets UTF-8 / Matrice-256).")

    prompt_ids = torch.tensor([text_to_bytes(prompt)], dtype=torch.long, device=dev)
    if prompt_ids.numel() == 0:
        prompt_ids = torch.tensor([[32]], dtype=torch.long, device=dev)

    t_gen0 = time.perf_counter()
    out_ids = model.generate(
        prompt_ids,
        max_new_tokens=int(max_new_bytes),
        temperature=float(temperature),
        top_k=int(top_k),
        use_cache=bool(use_cache),
    )
    gen_s = max(time.perf_counter() - t_gen0, 1e-6)
    new_bytes = int(out_ids.size(1) - prompt_ids.size(1))
    text = bytes_to_text(out_ids[0].tolist())
    if return_stats:
        stats = {
            "load_seconds": load_s,
            "gen_seconds": gen_s,
            "new_bytes": float(new_bytes),
            "bytes_per_s": float(new_bytes) / gen_s,
        }
        return text, stats
    return text


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Inference locale GbeByte SLM sans tokeniseur")
    p.add_argument("--checkpoint", type=str, required=True, help="Chemin du fichier .pt exporte")
    p.add_argument("--prompt", type=str, default="Nǔkplɔ́nmɛ ɖò Benɛɛto", help="Amorce UTF-8")
    p.add_argument("--max-new-bytes", type=int, default=120)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-k", type=int, default=40)
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument("--no-cache", action="store_true", help="Desactive le KV-cache hierarchique (debug)")
    p.add_argument("--stats", action="store_true", help="Affiche temps et debit (octets/s) sur stderr")
    return p


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = build_parser().parse_args()
    res = generate_from_checkpoint(
        checkpoint_path=args.checkpoint,
        prompt=args.prompt,
        max_new_bytes=args.max_new_bytes,
        temperature=args.temperature,
        top_k=args.top_k,
        device=args.device,
        use_cache=not args.no_cache,
        return_stats=bool(args.stats),
    )
    if args.stats:
        text, stats = res
        print(
            f"[gbebyte.infer] cache={not args.no_cache} | load={stats['load_seconds']:.2f}s | "
            f"{int(stats['new_bytes'])} octets en {stats['gen_seconds']:.2f}s ({stats['bytes_per_s']:.1f} octets/s)",
            file=sys.stderr,
        )
    else:
        text = res
    print(text)


if __name__ == "__main__":
    main()
