"""
export.py - turn a training checkpoint into a small int8 file for generate.py.

    .venv/bin/python export.py                                 # checkpoints/latest.pt -> checkpoints/model_int8.pt
    .venv/bin/python export.py --ckpt X.pt --out Y.pt

Only the EMA weights are kept (no raw weights, no optimizer state), quantized to
int8 with one scale per weight row: ~530 MB checkpoint -> ~34 MB.
Re-run it whenever you want generate.py to use a newer checkpoint.
"""

import argparse
import os

import torch

from model import load_checkpoint, quantize_state_dict_int8


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="checkpoints/latest.pt")
    p.add_argument("--out", default="checkpoints/model_int8.pt")
    args = p.parse_args()

    ckpt = load_checkpoint(args.ckpt, map_location="cpu")
    torch.save({"format": "int8",
                "weights": quantize_state_dict_int8(ckpt["ema"]),
                "model_config": ckpt["model_config"],
                "vocab": ckpt["vocab"],
                "step": ckpt["step"]}, args.out + ".tmp")
    os.replace(args.out + ".tmp", args.out)
    mb = lambda f: os.path.getsize(f) / 2**20
    print(f"Exported step {ckpt['step']:,}: {args.ckpt} ({mb(args.ckpt):.0f} MB) -> {args.out} ({mb(args.out):.1f} MB)")


if __name__ == "__main__":
    main()
