"""
train.py - train the pixel-art diffusion model.

    .venv/bin/python train.py                         # train with the defaults below
    .venv/bin/python train.py --max_steps 20000       # override any TrainConfig field
    .venv/bin/python train.py --resume                # continue from checkpoints/latest.pt

Every field of TrainConfig and ModelConfig can be overridden on the command
line, e.g.  --dim 256 --depth 6 --activation silu --patch_size 2

Outputs (in checkpoints/):
    latest.pt              model + EMA weights + optimizer state (for --resume / generate.py)
    samples_XXXXXXX.png    preview images for a fixed set of prompts
"""

import argparse
import json
import os
import time
from dataclasses import dataclass, asdict, fields

import numpy as np
import torch

from model import (ModelConfig, Denoiser, Tokenizer, flow_matching_loss, sample,
                   palette_to_rgba_table, tensor_to_rgba_uint8, save_grid, count_params, PAD, BOS,
                   load_checkpoint)


@dataclass
class TrainConfig:
    data_dir: str = "data"
    out_dir: str = "checkpoints"
    batch_size: int = 256
    max_steps: int = 100_000
    lr: float = 3e-4
    warmup_steps: int = 1000
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    caption_dropout: float = 0.1    # fraction of captions replaced by "" -> enables CFG
    ema_decay: float = 0.9995       # EMA weights usually give much nicer samples
    log_every: int = 100
    eval_every: int = 2000          # validation loss + preview images + checkpoint
    sample_steps: int = 40
    sample_cfg: float = 4.0
    bf16: bool = True               # mixed precision; faster on modern GPUs
    seed: int = 0
    resume: bool = False


PREVIEW_PROMPTS = [
    "red apple", "blue potion bottle", "iron sword", "green slime monster",
    "wooden treasure chest", "golden crown", "skeleton warrior", "pink flower",
    "fire spell", "a cat", "brown leather boots", "purple crystal",
    "ghost", "pizza slice", "castle tower", "space rocket",
]


def parse_args():
    """Build a command line flag for every field of TrainConfig and ModelConfig."""
    parser = argparse.ArgumentParser()
    for cls in (TrainConfig, ModelConfig):
        for f in fields(cls):
            if f.name == "vocab_size":
                continue  # determined from the data
            if f.type in (bool, "bool"):
                parser.add_argument(f"--{f.name}", action=argparse.BooleanOptionalAction, default=f.default)
            else:
                typ = {"int": int, "float": float, "str": str}.get(f.type, f.type)
                parser.add_argument(f"--{f.name}", type=typ, default=f.default)
    args = vars(parser.parse_args())
    tcfg = TrainConfig(**{k: args[k] for k in (f.name for f in fields(TrainConfig))})
    mcfg = ModelConfig(**{k: args[k] for k in (f.name for f in fields(ModelConfig)) if k in args})
    return tcfg, mcfg


# =============================================================================
# Data
# =============================================================================

def load_data(data_dir, max_text_len, device):
    """
    The whole dataset is small enough to live on the GPU:
        pixels:   1.4M x 256 palette indices (int16)  ~720 MB
        captions: 1.4M x 16 word ids         (int32)  ~90 MB
    so a "data loader" is just indexing with random row numbers.
    """
    tok_cache = os.path.join(data_dir, "captions_tokenized.npy")
    vocab_path = os.path.join(data_dir, "vocab.json")
    split = np.load(os.path.join(data_dir, "split.npy"))  # 0 = train, 1 = validation

    if os.path.exists(tok_cache) and os.path.exists(vocab_path):
        with open(vocab_path) as f:
            tokenizer = Tokenizer(json.load(f), max_text_len)
        caption_ids = np.load(tok_cache)
    else:
        print("Tokenizing captions (one-time, cached afterwards)...")
        with open(os.path.join(data_dir, "captions.json"), encoding="utf-8") as f:
            captions = json.load(f)
        train_caps = [c for c, s in zip(captions, split) if s == 0]
        tokenizer = Tokenizer.build(train_caps, max_text_len)
        caption_ids = np.array([tokenizer.encode(c) for c in captions], dtype=np.int32)
        np.save(tok_cache, caption_ids)
        with open(vocab_path, "w") as f:
            json.dump(tokenizer.itos, f)
    assert caption_ids.shape[1] == max_text_len, "delete data/captions_tokenized.npy after changing max_text_len"

    pixels = np.load(os.path.join(data_dir, "tokens.npy")).astype(np.int16)
    palette = np.load(os.path.join(data_dir, "palette.npy"))

    data = {
        "pixels": torch.from_numpy(pixels).to(device),
        "captions": torch.from_numpy(caption_ids).to(device),
        "rgba_table": palette_to_rgba_table(palette).to(device),
        "train_idx": torch.from_numpy(np.nonzero(split == 0)[0]).to(device),
        "val_idx": torch.from_numpy(np.nonzero(split == 1)[0]).to(device),
    }
    return data, tokenizer


def get_batch(data, idx, image_size):
    """Rows `idx` -> images (B, 4, H, W) in [-1, 1] and caption tokens (B, L)."""
    pix = data["pixels"][idx].long()                    # (B, 256) palette indices
    rgba = data["rgba_table"][pix]                      # (B, 256, 4)
    img = rgba.view(-1, image_size, image_size, 4).permute(0, 3, 1, 2).contiguous()
    return img, data["captions"][idx].long()


class BatchSampler:
    """Shuffles the training indices each epoch and hands out batches."""

    def __init__(self, indices, batch_size, generator):
        self.indices, self.batch_size, self.gen = indices, batch_size, generator
        self.epoch, self.pos, self.perm = 0, 0, None
        self._shuffle()

    def _shuffle(self):
        order = torch.randperm(len(self.indices), generator=self.gen).to(self.indices.device)
        self.perm, self.pos = self.indices[order], 0

    def next(self):
        if self.pos + self.batch_size > len(self.perm):
            self.epoch += 1
            self._shuffle()
        batch = self.perm[self.pos: self.pos + self.batch_size]
        self.pos += self.batch_size
        return batch


# =============================================================================
# Helpers
# =============================================================================

def lr_at(step, cfg: TrainConfig):
    """Linear warmup, then cosine decay down to 10% of the peak learning rate."""
    if step < cfg.warmup_steps:
        return cfg.lr * (step + 1) / cfg.warmup_steps
    progress = (step - cfg.warmup_steps) / max(1, cfg.max_steps - cfg.warmup_steps)
    return float(cfg.lr * (0.1 + 0.9 * 0.5 * (1 + np.cos(np.pi * min(progress, 1.0)))))


@torch.no_grad()
def update_ema(ema_model, model, decay):
    """ema = decay * ema + (1 - decay) * current  -- a smoothed copy of the weights."""
    for e, p in zip(ema_model.parameters(), model.parameters()):
        e.lerp_(p, 1 - decay)


@torch.no_grad()
def validation_loss(model, data, image_size, device, bf16, batches=8, batch_size=512):
    model.eval()
    losses = []
    # Same noise every time so the numbers are comparable between evaluations;
    # fork_rng restores the training RNG state afterwards.
    with torch.random.fork_rng(devices=[device] if device != "cpu" else []):
        torch.manual_seed(1234)
        for b in range(batches):
            idx = data["val_idx"][b * batch_size:(b + 1) * batch_size]
            if len(idx) == 0:
                break
            x0, tokens = get_batch(data, idx, image_size)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
                losses.append(flow_matching_loss(model, x0, tokens).item())
    model.train()
    return float(np.mean(losses))


@torch.no_grad()
def save_previews(model, tokenizer, path, tcfg, device):
    model.eval()
    tokens = tokenizer.encode_batch(PREVIEW_PROMPTS).to(device)
    g = torch.Generator(device=device).manual_seed(0)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=tcfg.bf16):
        x = sample(model, tokens, steps=tcfg.sample_steps, cfg_scale=tcfg.sample_cfg, generator=g)
    save_grid(tensor_to_rgba_uint8(x), path, scale=8, cols=8, background=(48, 48, 56))
    model.train()


# =============================================================================
# Main training loop
# =============================================================================

def main():
    tcfg, mcfg = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        print("WARNING: no GPU found, training on CPU will be very slow.")
        tcfg.bf16 = False
    torch.manual_seed(tcfg.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    os.makedirs(tcfg.out_dir, exist_ok=True)
    ckpt_path = os.path.join(tcfg.out_dir, "latest.pt")

    data, tokenizer = load_data(tcfg.data_dir, mcfg.max_text_len, device)
    mcfg.vocab_size = len(tokenizer)

    start_step = 0
    ckpt = None
    if tcfg.resume and os.path.exists(ckpt_path):
        ckpt = load_checkpoint(ckpt_path, map_location=device)
        mcfg = ModelConfig(**ckpt["model_config"])  # architecture must match the checkpoint
        start_step = ckpt["step"]
        print(f"Resuming from step {start_step}")

    model = Denoiser(mcfg).to(device)
    ema_model = Denoiser(mcfg).to(device)
    ema_model.load_state_dict(model.state_dict())
    ema_model.requires_grad_(False)

    # Weight decay only on matrices (Linear weights / embeddings), not on biases or norms.
    decay = [p for n, p in model.named_parameters() if p.dim() >= 2]
    no_decay = [p for n, p in model.named_parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": tcfg.weight_decay},
                             {"params": no_decay, "weight_decay": 0.0}],
                            lr=tcfg.lr, betas=(0.9, 0.99))

    if ckpt is not None:
        model.load_state_dict(ckpt["model"])
        ema_model.load_state_dict(ckpt["ema"])
        opt.load_state_dict(ckpt["optimizer"])

    print(f"Model config: {mcfg}")
    print(f"Parameters: {count_params(model) / 1e6:.2f}M "
          f"(text encoder {count_params(model.text_encoder) / 1e6:.2f}M)")
    print(f"Train images: {len(data['train_idx']):,}  val images: {len(data['val_idx']):,}  vocab: {len(tokenizer):,}")

    gen = torch.Generator().manual_seed(tcfg.seed + start_step)
    sampler = BatchSampler(data["train_idx"], tcfg.batch_size, gen)
    empty_caption = torch.full((mcfg.max_text_len,), PAD, device=device)
    empty_caption[0] = BOS

    def save_checkpoint(step):
        torch.save({"model": model.state_dict(), "ema": ema_model.state_dict(),
                    "optimizer": opt.state_dict(), "step": step,
                    "model_config": mcfg.to_dict(), "train_config": asdict(tcfg),
                    "vocab": tokenizer.itos}, ckpt_path + ".tmp")
        os.replace(ckpt_path + ".tmp", ckpt_path)

    model.train()
    t0, running = time.time(), []
    for step in range(start_step, tcfg.max_steps):
        for group in opt.param_groups:
            group["lr"] = lr_at(step, tcfg)

        x0, tokens = get_batch(data, sampler.next(), mcfg.image_size)

        # Caption dropout: sometimes train without the caption, so the model also
        # learns the unconditional distribution needed for classifier-free guidance.
        drop = torch.rand(tokens.shape[0], device=device) < tcfg.caption_dropout
        tokens = torch.where(drop[:, None], empty_caption[None], tokens)

        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=tcfg.bf16):
            loss = flow_matching_loss(model, x0, tokens)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg.grad_clip)
        opt.step()
        # ramp EMA decay up early on so the EMA isn't stuck on random init weights
        update_ema(ema_model, model, min(tcfg.ema_decay, (1 + step) / (10 + step)))

        running.append(loss.detach())
        if (step + 1) % tcfg.log_every == 0:
            avg = torch.stack(running).mean().item()
            running = []
            dt = time.time() - t0
            t0 = time.time()
            ips = tcfg.log_every * tcfg.batch_size / dt
            print(f"step {step + 1:>7} | loss {avg:.4f} | grad {grad_norm.item():.2f} | "
                  f"lr {lr_at(step, tcfg):.2e} | epoch {sampler.epoch} | {ips:,.0f} img/s", flush=True)

        if (step + 1) % tcfg.eval_every == 0 or step + 1 == tcfg.max_steps:
            vl = validation_loss(ema_model, data, mcfg.image_size, device, tcfg.bf16)
            preview = os.path.join(tcfg.out_dir, f"samples_{step + 1:07d}.png")
            save_previews(ema_model, tokenizer, preview, tcfg, device)
            save_checkpoint(step + 1)
            print(f"  -> val loss (EMA) {vl:.4f} | saved {ckpt_path} and {preview}", flush=True)
            t0 = time.time()

    print("Done.")


if __name__ == "__main__":
    main()
