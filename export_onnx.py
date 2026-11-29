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


def save_int8_weights_fp32_compute(src, dst, group=64, min_size=1024):
    """
    Store large fp32 weights as int8 (one fp32 scale per group of `group` values) and
    rebuild them in the graph with plain ops:  Reshape(Cast(q, float) * scale, shape).
    All inputs are constants, so ONNX Runtime constant-folds this into ordinary fp32
    weights when the session is created: the download is ~4x smaller than fp32, but the
    GPU only ever sees fp32 math (works without WebGPU's "shader-f16" feature).
    (DequantizeLinear would be the standard op, but ORT deliberately doesn't fold it.)
    """
    import onnx
    from onnx import helper, numpy_helper, TensorProto
    m = onnx.load(src)
    g = m.graph
    new_inits, nodes = [], []
    for init in list(g.initializer):
        if init.data_type != TensorProto.FLOAT:
            new_inits.append(init); continue
        w = numpy_helper.to_array(init)
        if w.size < min_size or w.size % group:
            new_inits.append(init); continue        # small tensors (biases, norms) stay fp32
        n = init.name
        wg = w.reshape(-1, group)
        scale = np.maximum(np.abs(wg).max(axis=1, keepdims=True) / 127, 1e-12).astype(np.float32)
        q = np.clip(np.round(wg / scale), -127, 127).astype(np.int8)
        new_inits += [numpy_helper.from_array(q, n + "__q"), numpy_helper.from_array(scale, n + "__scale"),
                      numpy_helper.from_array(np.array(w.shape, dtype=np.int64), n + "__shape")]
        nodes += [helper.make_node("Cast", [n + "__q"], [n + "__qf"], to=TensorProto.FLOAT, name=n + "__cast"),
                  helper.make_node("Mul", [n + "__qf", n + "__scale"], [n + "__deq"], name=n + "__mul"),
                  helper.make_node("Reshape", [n + "__deq", n + "__shape"], [n], name=n + "__reshape")]
    del g.initializer[:]
    g.initializer.extend(new_inits)
    for node in reversed(nodes):
        g.node.insert(0, node)
    onnx.checker.check_model(m)
    onnx.save(m, dst)


def file_hash(path):
    import hashlib
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()[:12]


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

    # GPU model: weights stored as int8, turned back into fp32 when the model loads
    # (see save_int8_weights_fp32_compute), so the GPU computes in fp32.
    gpu_path = os.path.join(args.out_dir, "model_gpu.onnx")
    save_int8_weights_fp32_compute(fp32_path, gpu_path)

    with open(os.path.join(args.out_dir, "vocab.json"), "w") as f:
        # ?v=<content hash> so a browser never mixes a cached old model with a new page
        files = {k: f"{os.path.basename(p)}?v={file_hash(p)}" for k, p in (("cpu", int8_path), ("gpu", gpu_path))}
        json.dump({"vocab": tok.itos, "max_len": cfg.max_text_len, "step": ckpt["step"],
                   "channels": cfg.channels, "image_size": cfg.image_size, "files": files}, f)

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
