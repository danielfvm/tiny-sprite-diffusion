"""
generate.py - generate pixel-art sprites from a text prompt.

    .venv/bin/python generate.py "red apple"
    .venv/bin/python generate.py "blue slime monster" --n 16 --cfg 5 --steps 50 --seed 42
    .venv/bin/python generate.py "golden key" --n 1 --out key.png --scale 16

Uses checkpoints/model_int8.pt by default (create/refresh it with export.py).
Pass --ckpt checkpoints/latest.pt to use the full-precision training checkpoint.

Writes a PNG with transparent background (each sprite is 16x16, upscaled with
nearest-neighbour by --scale so the pixels stay crisp).
"""

import argparse
import os

import numpy as np
import torch

from model import (ModelConfig, Denoiser, Tokenizer, sample, tensor_to_rgba_uint8, save_grid, split_words,
                   load_checkpoint, dequantize_state_dict_int8)


def snap_to_palette(images, palette):
    """Optional: replace every pixel's colour with the closest colour from the dataset palette."""
    out = images.copy()
    pal = palette.astype(np.int32)[1:]                           # skip index 0 (transparent)
    rgb = out[..., :3].reshape(-1, 1, 3).astype(np.int32)
    nearest = ((rgb - pal[None]) ** 2).sum(-1).argmin(1)
    out[..., :3] = pal[nearest].reshape(out[..., :3].shape)
    out[..., :3] *= (out[..., 3:] > 0)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("prompt", type=str)
    p.add_argument("--ckpt", default="checkpoints/model_int8.pt",
                   help="int8 export (default, made by export.py) or a full training checkpoint")
    p.add_argument("--n", type=int, default=16, help="how many images to generate")
    p.add_argument("--steps", type=int, default=50, help="denoising steps (more = slower, slightly better)")
    p.add_argument("--cfg", type=float, default=4.0, help="guidance scale: 1 = off, higher = follow prompt more")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--scale", type=int, default=8, help="upscale factor for the saved PNG")
    p.add_argument("--out", default="output.png")
    p.add_argument("--no-ema", action="store_true", help="use raw weights instead of the EMA weights")
    p.add_argument("--snap-palette", action="store_true", help="snap colours to the dataset palette")
    p.add_argument("--separate", action="store_true",
                   help="save each sprite as its own file (output_00.png, ...) instead of one grid")
    p.add_argument("--background", type=str, default=None,
                   help='solid background as "r,g,b" (default: transparent)')
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if not os.path.exists(args.ckpt):
        raise SystemExit(f"{args.ckpt} not found. Create it with:  .venv/bin/python export.py"
                         if args.ckpt.endswith("model_int8.pt") else f"{args.ckpt} not found.")
    # Load to CPU first: a training checkpoint also holds raw weights + optimizer
    # state, which would otherwise take up GPU memory for nothing.
    ckpt = load_checkpoint(args.ckpt, map_location="cpu")
    cfg = ModelConfig(**ckpt["model_config"])
    tokenizer = Tokenizer(ckpt["vocab"], cfg.max_text_len)

    if ckpt.get("format") == "int8":
        if args.no_ema:
            raise SystemExit("--no-ema needs a full training checkpoint (--ckpt checkpoints/latest.pt)")
        state = dequantize_state_dict_int8(ckpt["weights"])
    else:
        state = ckpt["model"] if args.no_ema else ckpt["ema"]
    model = Denoiser(cfg)
    model.load_state_dict(state)
    model.to(device).eval()
    step = ckpt["step"]
    del ckpt, state
    print(f"Loaded {args.ckpt} (trained for {step:,} steps)")

    unknown = [w for w in split_words(args.prompt) if w not in tokenizer.stoi]
    if unknown:
        print(f"Note: words not in the training vocabulary are ignored: {unknown}")

    tokens = tokenizer.encode_batch([args.prompt] * args.n).to(device)
    gen = torch.Generator(device=device)
    gen.manual_seed(args.seed if args.seed is not None else torch.seed() % 2**63)

    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
        x = sample(model, tokens, steps=args.steps, cfg_scale=args.cfg, generator=gen)

    images = tensor_to_rgba_uint8(x)
    if args.snap_palette:
        images = snap_to_palette(images, np.load("data/palette.npy"))
    bg = tuple(int(v) for v in args.background.split(",")) if args.background else None
    if args.separate and len(images) > 1:
        stem, ext = os.path.splitext(args.out)
        paths = [f"{stem}_{i:02d}{ext or '.png'}" for i in range(len(images))]
        for img, path in zip(images, paths):
            save_grid([img], path, scale=args.scale, background=bg)
        print(f"Saved {args.n} image(s) for '{args.prompt}' to {paths[0]} ... {paths[-1]}")
    else:
        save_grid(images, args.out, scale=args.scale, background=bg)
        print(f"Saved {args.n} image(s) for '{args.prompt}' to {args.out}")


if __name__ == "__main__":
    main()
