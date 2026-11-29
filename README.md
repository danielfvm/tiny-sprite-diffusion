# Tiny Sprite Diffusion

A small text-to-image diffusion model (35M parameters) that draws **16×16 pixel-art sprites** from a short prompt, trained from scratch. It runs entirely in your browser: no server, no install.

**▶ Try it: [danielfvm.github.io/tiny-sprite-diffusion](https://danielfvm.github.io/tiny-sprite-diffusion/)**

![24 generated sprites: apple, potion, sword, slime, treasure chest, crown, skeleton, flower, fire, cat, boots, crystal, ghost, pizza, tower, rocket, blue slime, wand, potion, dragon, mushroom, shield, key and bow](assets/showcase.png)

*One sprite per prompt, straight from the model (shown enlarged 6×).*

## Using the web demo

1. Open the [demo page](https://danielfvm.github.io/tiny-sprite-diffusion/) and wait until the status line says *Model loaded*. The first visit downloads roughly 60–100 MB (the model plus the ONNX runtime). Your browser caches it afterwards.
2. Type a prompt such as `blue slime`, `iron sword`, `golden crown` or `wooden treasure chest`, then press **Generate**.
3. The sprite appears enlarged and at its real 16×16 size. Use **Download 16×16 PNG** to save it with a transparent background. Earlier results stay below as thumbnails; click one to show it again.

**Settings**

| Setting | What it does |
|---|---|
| Steps | Denoising steps. Fewer is faster, more is a little cleaner. 20–30 is a good range. |
| Guidance | How strongly the sprite follows the prompt. 1 = ignore the prompt; around 4 works well. |
| Seed | Same prompt + same seed = same sprite. Leave empty for a random one. |
| Device | **Auto** uses your GPU through WebGPU when the browser supports it, otherwise the CPU. |

**Tips**

- The model knows about 8,600 words, all from the training captions. Unknown words are ignored, and the page lists them under the image.
- Short, concrete prompts work best: an object plus a colour or material (`red apple`, `purple crystal`, `leather boots`).
- On the CPU, a sprite takes a few seconds. GitHub Pages can't send the headers browsers require for multi-threaded WebAssembly, so the hosted demo uses a single CPU thread. Run it locally (below) for multi-threading.

## Running locally

Requires Python 3 and, for training, a GPU with PyTorch.

```bash
python -m venv .venv
.venv/bin/pip install torch numpy pillow
```

**Web demo:** `python demo/serve.py` serves the demo at <http://localhost:8000> with multi-threading enabled.

**Generate from the command line:**

```bash
.venv/bin/python generate.py "blue slime"                            # 16 variations in one grid, enlarged 8x
.venv/bin/python generate.py "blue slime" --n 1 --scale 1             # a single 16x16 PNG
.venv/bin/python generate.py "iron sword" --n 8 --scale 1 --separate  # 8 separate 16x16 PNGs
```

`generate.py` uses `checkpoints/model_int8.pt`, which `export.py` creates from a training checkpoint (see below). Trained weights are not part of this repository, apart from the ONNX models the web demo uses.

## Training

1. Download `pixel-art-16x16-1.4m.zip` from the [dataset page](https://huggingface.co/datasets/Angais/pixel-art-atlas-1.4m/tree/main) and extract it into `data/`, so you get `data/tokens.npy`, `data/captions.json` and so on.
2. Train. The whole dataset is loaded onto the GPU (about 0.8 GB). These settings fit in 16 GB of VRAM:

   ```bash
   .venv/bin/python train.py --use_fast_attention --batch_size 128
   .venv/bin/python train.py --use_fast_attention --batch_size 128 --resume   # continue later
   ```

   Every 2,000 steps it saves `checkpoints/latest.pt` and a preview grid. Every setting can be changed on the command line, e.g. `--dim 256 --depth 6 --patch_size 2`.
3. Export:

   ```bash
   .venv/bin/python export.py        # checkpoints/model_int8.pt (34 MB) for generate.py
   .venv/bin/pip install onnx onnxruntime onnxscript
   .venv/bin/python export_onnx.py   # demo/model_int8.onnx (CPU) + demo/model_gpu.onnx (GPU) for the web demo
   ```

## How it works

- **Denoiser:** a Diffusion Transformer (DiT) with 8 blocks, width 384 and adaLN-Zero conditioning. Every pixel is one token (256 tokens per sprite), and the 4 channels are RGB plus alpha.
- **Text encoder:** a small 4-layer transformer trained from scratch together with the denoiser, with one token per word. Cross-attention lets each pixel look at the caption words.
- **Training objective:** flow matching (rectified flow) with logit-normal timestep sampling. 10% of captions are dropped during training, so sampling can use classifier-free guidance.
- **Sampling:** Euler steps from noise to image, the same in Python (`model.py`) and in JavaScript (`demo/index.html`).
- **In the browser:** [ONNX Runtime Web](https://onnxruntime.ai/) runs the model on the GPU through WebGPU (weights stored as fp16, math in fp32, so it also works on GPUs without fp16 support), or an int8 version on the CPU through WebAssembly. If the GPU fails, the page switches to the CPU automatically.

The demo model was trained for 40,000 steps at batch size 128 (about 5M images, under 4 epochs) on a single 16 GB GPU.

## Dataset

Trained on **[Pixel Art Atlas · 1.4M Synthetic Sprites](https://huggingface.co/datasets/Angais/pixel-art-atlas-1.4m)** by Angais: 1,409,404 native 16×16 sprites with transparent backgrounds and English captions, covering 6,194 subjects. The dataset is released under [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/).

The dataset's sprites are AI-generated, by Krea 2 Turbo with a pixel-art LoRA. According to the dataset card, its captions are approximate labels, so the generated sprites may not match every detail of a prompt. See the [dataset card](https://huggingface.co/datasets/Angais/pixel-art-atlas-1.4m) for provenance and the applicable Krea terms.
