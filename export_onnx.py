"""
export_onnx.py - export the denoiser to ONNX for the browser demo (demo/).

    .venv/bin/python export_onnx.py            # checkpoints/latest.pt -> demo/model_int8.onnx (CPU), demo/model_gpu.onnx (GPU) + demo/vocab.json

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


def save_fp16_weights_fp32_compute(src, dst, min_size=1024):
    """Store large fp32 initializers as fp16 + a Cast back to fp32 (graph math stays fp32)."""
    import onnx
    from onnx import helper, numpy_helper, TensorProto
    m = onnx.load(src)
    g = m.graph
    casts = []
    for init in g.initializer:
        if init.data_type != TensorProto.FLOAT:
            continue
        arr = numpy_helper.to_array(init)
        if arr.size < min_size:
            continue
        name = init.name
        init.CopyFrom(numpy_helper.from_array(arr.astype(np.float16), name + "__fp16"))
        casts.append(helper.make_node("Cast", [name + "__fp16"], [name], to=TensorProto.FLOAT,
                                      name=name + "__to_fp32"))
    for n in reversed(casts):
        g.node.insert(0, n)
    onnx.checker.check_model(m)
    onnx.save(m, dst)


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

    # GPU model: weights *stored* as fp16 (half the download), but every weight goes
    # through a Cast to fp32, so the GPU computes in fp32. ONNX Runtime constant-folds
    # those Casts on the CPU when the session is created, so this also works on GPUs
    # without WebGPU's "shader-f16" feature.
    gpu_path = os.path.join(args.out_dir, "model_gpu.onnx")
    save_fp16_weights_fp32_compute(fp32_path, gpu_path)

    with open(os.path.join(args.out_dir, "vocab.json"), "w") as f:
        json.dump({"vocab": tok.itos, "max_len": cfg.max_text_len, "step": ckpt["step"],
                   "channels": cfg.channels, "image_size": cfg.image_size}, f)

    # Sanity check against PyTorch (int8 differs a bit per step; samples look the same)
    import onnxruntime as ort
    with torch.no_grad():
        ref = model(x, t, tokens).numpy()
    feeds = {"x": x.numpy(), "t": t.numpy(), "tokens": tokens.numpy()}
    for path in (fp32_path, int8_path, gpu_path):
        out = ort.InferenceSession(path).run(None, feeds)[0]
        print(f"{path}: {os.path.getsize(path) / 2**20:.1f} MB, max |diff| vs PyTorch {np.abs(out - ref).max():.4f}")
    os.remove(fp32_path)  # the demo only needs the int8 model
    print(f"exported step {ckpt['step']:,}")


if __name__ == "__main__":
    main()
