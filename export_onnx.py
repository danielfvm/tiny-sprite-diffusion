"""
export_onnx.py - export the denoiser to ONNX for the browser demo (demo/).

    .venv/bin/python export_onnx.py            # checkpoints/latest.pt -> demo/model_int8.onnx (CPU), demo/model_fp16.onnx (GPU) + demo/vocab.json

One model call = one denoising step for one sprite: inputs are a batch of 2
(conditional + unconditional, for classifier-free guidance). The sampling loop
itself runs in JavaScript (demo/index.html).
"""

import argparse
import dataclasses
import json
import os

import numpy as np
import torch

from model import ModelConfig, Denoiser, Tokenizer, load_checkpoint


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="checkpoints/latest.pt")
    p.add_argument("--out_dir", default="demo")
    args = p.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    ckpt = load_checkpoint(args.ckpt, map_location="cpu")
    # Hand-written attention: exports to plain MatMul/Softmax ops that every ONNX runtime supports.
    cfg = dataclasses.replace(ModelConfig(**ckpt["model_config"]), use_fast_attention=False)
    model = Denoiser(cfg)
    model.load_state_dict(ckpt["ema"])
    model.eval()

    tok = Tokenizer(ckpt["vocab"], cfg.max_text_len)
    x = torch.randn(2, cfg.channels, cfg.image_size, cfg.image_size)
    t = torch.full((2,), 0.5)
    tokens = tok.encode_batch(["blue slime", ""])

    fp32_path = os.path.join(args.out_dir, "model_fp32.tmp.onnx")  # deleted below
    torch.onnx.export(model, (x, t, tokens), fp32_path, input_names=["x", "t", "tokens"],
                      output_names=["v"], dynamo=True, external_data=False)

    from onnxruntime.quantization import quantize_dynamic, QuantType
    int8_path = os.path.join(args.out_dir, "model_int8.onnx")
    quantize_dynamic(fp32_path, int8_path, weight_type=QuantType.QInt8)

    # fp16 copy for WebGPU (the int8 ops above are CPU-oriented). Inputs/outputs stay fp32.
    import onnx
    from onnxruntime.transformers.float16 import convert_float_to_float16
    fp16_path = os.path.join(args.out_dir, "model_fp16.onnx")
    onnx.save(convert_float_to_float16(onnx.load(fp32_path), keep_io_types=True), fp16_path)

    with open(os.path.join(args.out_dir, "vocab.json"), "w") as f:
        json.dump({"vocab": tok.itos, "max_len": cfg.max_text_len, "step": ckpt["step"],
                   "channels": cfg.channels, "image_size": cfg.image_size}, f)

    # Sanity check against PyTorch (int8 differs a bit per step; samples look the same)
    import onnxruntime as ort
    with torch.no_grad():
        ref = model(x, t, tokens).numpy()
    feeds = {"x": x.numpy(), "t": t.numpy(), "tokens": tokens.numpy()}
    for path in (fp32_path, int8_path, fp16_path):
        out = ort.InferenceSession(path).run(None, feeds)[0]
        print(f"{path}: {os.path.getsize(path) / 2**20:.1f} MB, max |diff| vs PyTorch {np.abs(out - ref).max():.4f}")
    os.remove(fp32_path)  # the demo only needs the int8 model
    print(f"exported step {ckpt['step']:,}")


if __name__ == "__main__":
    main()
