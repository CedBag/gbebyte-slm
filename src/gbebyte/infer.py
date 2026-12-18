"""Inference locale rapide sur checkpoint GbeByte (.pt) en Francais, Yoruba et Fongbe."""

from __future__ import annotations

import argparse
import sys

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
) -> str:
    if device == "auto":
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        dev = torch.device(device)

    model, _ = GbeByteSLM.from_checkpoint(checkpoint_path, map_location=dev)
    if model.config.arch_type == "bpe":
        raise ValueError("gbebyte.infer supporte les modeles sans tokeniseur (octets UTF-8 / Matrice-256).")

    prompt_ids = torch.tensor([text_to_bytes(prompt)], dtype=torch.long, device=dev)
    if prompt_ids.numel() == 0:
        prompt_ids = torch.tensor([[32]], dtype=torch.long, device=dev)

    out_ids = model.generate(
        prompt_ids,
        max_new_tokens=int(max_new_bytes),
        temperature=float(temperature),
        top_k=int(top_k),
    )
    return bytes_to_text(out_ids[0].tolist())


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Inference locale GbeByte SLM sans tokeniseur")
    p.add_argument("--checkpoint", type=str, required=True, help="Chemin du fichier .pt exporte")
    p.add_argument("--prompt", type=str, default="Nǔkplɔ́nmɛ ɖò Benɛɛto", help="Amorce UTF-8")
    p.add_argument("--max-new-bytes", type=int, default=120)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-k", type=int, default=40)
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    return p


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = build_parser().parse_args()
    text = generate_from_checkpoint(
        checkpoint_path=args.checkpoint,
        prompt=args.prompt,
        max_new_bytes=args.max_new_bytes,
        temperature=args.temperature,
        top_k=args.top_k,
        device=args.device,
    )
    print(text)


if __name__ == "__main__":
    main()
