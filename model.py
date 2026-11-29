"""
model.py - everything that defines the tiny pixel-art diffusion model.

Read this file top to bottom. It is plain PyTorch; the only library "building
blocks" used are:
    nn.Linear     y = x @ W.T + b            (a learnable matrix multiply)
    nn.Embedding  a learnable lookup table   (row i = vector for token i)
    nn.LayerNorm  (x - mean) / std per vector, optionally with learnable scale/shift
Everything else - attention, the transformer blocks, the conditioning, the
noise process and the sampler - is written out here by hand.

Big picture
-----------
Images are 16x16 RGBA sprites, stored as a tensor of shape (B, 4, 16, 16) with
values in [-1, 1].

We use the "flow matching" / "rectified flow" formulation of diffusion (the one
used by Stable Diffusion 3 and Flux). It is the simplest one to understand:

    x0    = a real image
    noise = pure Gaussian noise, same shape
    t     = a random number in [0, 1]
    x_t   = (1 - t) * x0 + t * noise        <- straight line from image to noise

The network gets (x_t, t, caption) and must predict the *velocity*
    v = noise - x0
i.e. the direction pointing from the image towards the noise along that line.

To generate, start at t=1 with pure noise and walk backwards along the
predicted velocity in small steps until t=0 (see `sample()` at the bottom).

The network has two parts:
    TextEncoder  - turns the caption's words into a sequence of vectors
    Denoiser     - a "Diffusion Transformer" (DiT): every pixel (or patch of
                   pixels) becomes a token; tokens attend to each other
                   (self-attention) and to the caption (cross-attention).
"""

import math
import re
from dataclasses import dataclass, asdict

import torch
import torch.nn as nn


# =============================================================================
# Configuration: change the shape of the model here (or override in train.py)
# =============================================================================

@dataclass
class ModelConfig:
    image_size: int = 16        # sprites are 16x16
    channels: int = 4           # R, G, B, Alpha
    patch_size: int = 1         # 1 = every pixel is its own token (256 tokens)
                                # 2 = 2x2 pixel patches (64 tokens, ~4x faster)
    dim: int = 384              # width of every token vector in the denoiser
    depth: int = 8              # number of denoiser transformer blocks
    heads: int = 6              # attention heads (dim must be divisible by heads)
    mlp_ratio: float = 4.0      # hidden size of the MLP = dim * mlp_ratio

    # Text encoder
    vocab_size: int = 10000     # filled in by train.py from the actual vocabulary
    max_text_len: int = 16      # [BOS] + up to 15 words (captions have <= 12)
    text_dim: int = 256
    text_depth: int = 4
    text_heads: int = 4

    activation: str = "gelu"    # "gelu", "silu" or "relu" - see make_activation
    use_fast_attention: bool = False  # True = use PyTorch's fused kernel
                                      # (same math as our hand-written version,
                                      # just faster / less memory)

    def to_dict(self):
        return asdict(self)


def make_activation(name: str) -> nn.Module:
    """The non-linearity used inside every MLP. Swap it and see what happens."""
    if name == "gelu":
        return nn.GELU(approximate="tanh")  # smooth ReLU: x * Phi(x)
    if name == "silu":
        return nn.SiLU()                    # x * sigmoid(x)
    if name == "relu":
        return nn.ReLU()                    # max(0, x)
    raise ValueError(f"unknown activation {name}")


# =============================================================================
# Tokenizer: caption string -> list of integer word ids
# =============================================================================

PAD, BOS, UNK = 0, 1, 2          # special token ids
SPECIAL_TOKENS = ["<pad>", "<bos>", "<unk>"]


def split_words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", text.lower())


class Tokenizer:
    """
    Simplest possible tokenizer: one token per word.
    Every caption becomes  [BOS, word1, word2, ..., PAD, PAD, ...]  of fixed length.
    The BOS ("beginning of sequence") token is always present. An *empty*
    caption is therefore just [BOS], which is what we use as the
    "unconditional" input for classifier-free guidance.
    """

    def __init__(self, words: list[str], max_len: int):
        self.itos = list(words)                       # id -> word
        self.stoi = {w: i for i, w in enumerate(words)}  # word -> id
        self.max_len = max_len

    @classmethod
    def build(cls, captions, max_len, min_count=2):
        from collections import Counter
        counts = Counter(w for c in captions for w in split_words(c))
        words = [w for w, n in counts.most_common() if n >= min_count]
        return cls(SPECIAL_TOKENS + words, max_len)

    def __len__(self):
        return len(self.itos)

    def encode(self, text: str) -> list[int]:
        ids = [BOS] + [self.stoi.get(w, UNK) for w in split_words(text)]
        ids = ids[: self.max_len]
        return ids + [PAD] * (self.max_len - len(ids))

    def encode_batch(self, texts) -> torch.Tensor:
        return torch.tensor([self.encode(t) for t in texts], dtype=torch.long)


# =============================================================================
# Attention - written out by hand
# =============================================================================

class Attention(nn.Module):
    """
    Multi-head attention.

    Self-attention:  queries, keys and values all come from x.
    Cross-attention: queries come from x, keys and values come from `context`
                     (here: the caption tokens). This is how the text steers
                     the image.

    For each head:
        Q = x W_q,  K = ctx W_k,  V = ctx W_v
        scores  = Q K^T / sqrt(head_dim)       how much each query "matches" each key
        weights = softmax(scores, over keys)   turn into probabilities (rows sum to 1)
        out     = weights V                    weighted average of the values
    Heads are concatenated and mixed with a final linear layer W_o.
    """

    def __init__(self, dim, heads, context_dim=None, use_fast=False):
        super().__init__()
        assert dim % heads == 0, "dim must be divisible by heads"
        context_dim = context_dim or dim
        self.heads = heads
        self.head_dim = dim // heads
        self.use_fast = use_fast
        self.to_q = nn.Linear(dim, dim)
        self.to_k = nn.Linear(context_dim, dim)
        self.to_v = nn.Linear(context_dim, dim)
        self.to_out = nn.Linear(dim, dim)

    def forward(self, x, context=None, mask=None):
        """
        x:       (B, N, dim)        the tokens asking the questions
        context: (B, M, ctx_dim)    the tokens being looked at (default: x itself)
        mask:    (B, M) bool        True = real token, False = padding to ignore
        """
        context = x if context is None else context
        B, N, _ = x.shape
        M = context.shape[1]

        # Project, then split the feature dimension into `heads` separate heads:
        # (B, N, dim) -> (B, heads, N, head_dim)
        q = self.to_q(x).view(B, N, self.heads, self.head_dim).transpose(1, 2)
        k = self.to_k(context).view(B, M, self.heads, self.head_dim).transpose(1, 2)
        v = self.to_v(context).view(B, M, self.heads, self.head_dim).transpose(1, 2)

        # The attention mask broadcasts over heads and queries: (B, 1, 1, M)
        attn_mask = None if mask is None else mask[:, None, None, :]

        if self.use_fast:
            # Exactly the same computation as the `else` branch, fused into one
            # optimized GPU kernel.
            out = nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        else:
            scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)  # (B, h, N, M)
            if attn_mask is not None:
                # padding keys get -inf, so softmax gives them weight 0
                scores = scores.masked_fill(~attn_mask, float("-inf"))
            weights = scores.float().softmax(dim=-1).to(v.dtype)  # softmax in fp32 for stability
            out = weights @ v                                      # (B, h, N, head_dim)

        # Glue the heads back together: (B, h, N, head_dim) -> (B, N, dim)
        out = out.transpose(1, 2).reshape(B, N, self.heads * self.head_dim)
        return self.to_out(out)


class MLP(nn.Module):
    """Per-token feed-forward network: Linear -> activation -> Linear."""

    def __init__(self, dim, hidden, activation):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden)
        self.act = make_activation(activation)
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


# =============================================================================
# Text encoder: word ids -> sequence of vectors
# =============================================================================

class TextBlock(nn.Module):
    """Standard pre-norm transformer block: x += Attn(LN(x)); x += MLP(LN(x))."""

    def __init__(self, dim, heads, mlp_ratio, activation, use_fast):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = Attention(dim, heads, use_fast=use_fast)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = MLP(dim, int(dim * mlp_ratio), activation)

    def forward(self, x, mask):
        x = x + self.attn(self.norm1(x), mask=mask)
        x = x + self.mlp(self.norm2(x))
        return x


class TextEncoder(nn.Module):
    """
    A small transformer trained from scratch together with the denoiser
    (no pretrained CLIP/T5). It only needs to learn the ~9k words in the dataset.
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.token_emb = nn.Embedding(cfg.vocab_size, cfg.text_dim)
        self.pos_emb = nn.Parameter(torch.randn(1, cfg.max_text_len, cfg.text_dim) * 0.02)
        self.blocks = nn.ModuleList([
            TextBlock(cfg.text_dim, cfg.text_heads, cfg.mlp_ratio, cfg.activation, cfg.use_fast_attention)
            for _ in range(cfg.text_depth)
        ])
        self.norm = nn.LayerNorm(cfg.text_dim)

    def forward(self, tokens):
        """
        tokens: (B, L) word ids
        returns
            seq:    (B, L, text_dim)  one vector per word  -> used by cross-attention
            pooled: (B, text_dim)     average over real words -> a single summary vector
            mask:   (B, L) bool       which positions are real words
        """
        mask = tokens != PAD
        x = self.token_emb(tokens) + self.pos_emb[:, : tokens.shape[1]]
        for block in self.blocks:
            x = block(x, mask)
        x = self.norm(x)
        m = mask.unsqueeze(-1).to(x.dtype)
        pooled = (x * m).sum(1) / m.sum(1)
        return x, pooled, mask


# =============================================================================
# Timestep embedding: scalar t in [0,1] -> vector
# =============================================================================

def sinusoidal_embedding(t, dim, max_period=10000.0):
    """
    Same trick as positional encodings in the original Transformer: represent a
    number with sines and cosines at many different frequencies, so the network
    can easily tell nearby values apart.
    t: (B,) -> (B, dim)
    """
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) * torch.arange(half, device=t.device) / half)
    args = (t[:, None].float() * 1000.0) * freqs[None]   # scale t from [0,1] to [0,1000]
    return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)


class TimestepEmbedder(nn.Module):
    def __init__(self, dim, activation, freq_dim=256):
        super().__init__()
        self.freq_dim = freq_dim
        self.mlp = nn.Sequential(nn.Linear(freq_dim, dim), make_activation(activation), nn.Linear(dim, dim))

    def forward(self, t):
        return self.mlp(sinusoidal_embedding(t, self.freq_dim))


# =============================================================================
# Denoiser: Diffusion Transformer (DiT) with adaLN-Zero + cross-attention
# =============================================================================

def modulate(x, shift, scale):
    """Apply a per-sample shift and scale to every token: x * (1 + scale) + shift."""
    return x * (1 + scale[:, None, :]) + shift[:, None, :]


class DiTBlock(nn.Module):
    """
    One denoiser block. Three sub-layers, each wrapped as  x = x + gate * f(modulate(LN(x)))

        1. self-attention   pixels look at other pixels    (global structure)
        2. cross-attention  pixels look at caption words   (what to draw)
        3. MLP              per-pixel processing

    "adaLN-Zero" conditioning: the vector `c` (timestep + caption summary) is
    turned into a shift, scale and gate for each sub-layer. This tells every
    block *how noisy* the input is. The gates are initialised to zero, so at the
    start of training each block is the identity function - this makes deep
    diffusion transformers train much more stably.
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        d = cfg.dim
        self.norm1 = nn.LayerNorm(d, elementwise_affine=False)
        self.self_attn = Attention(d, cfg.heads, use_fast=cfg.use_fast_attention)
        self.norm2 = nn.LayerNorm(d, elementwise_affine=False)
        self.cross_attn = Attention(d, cfg.heads, context_dim=cfg.text_dim, use_fast=cfg.use_fast_attention)
        self.norm3 = nn.LayerNorm(d, elementwise_affine=False)
        self.mlp = MLP(d, int(d * cfg.mlp_ratio), cfg.activation)

        # c -> 9 vectors: (shift, scale, gate) for each of the 3 sub-layers
        self.adaLN = nn.Sequential(nn.SiLU(), nn.Linear(d, 9 * d))
        nn.init.zeros_(self.adaLN[1].weight)
        nn.init.zeros_(self.adaLN[1].bias)

    def forward(self, x, c, text, text_mask):
        s1, sc1, g1, s2, sc2, g2, s3, sc3, g3 = self.adaLN(c).chunk(9, dim=-1)
        x = x + g1[:, None] * self.self_attn(modulate(self.norm1(x), s1, sc1))
        x = x + g2[:, None] * self.cross_attn(modulate(self.norm2(x), s2, sc2), context=text, mask=text_mask)
        x = x + g3[:, None] * self.mlp(modulate(self.norm3(x), s3, sc3))
        return x


class Denoiser(nn.Module):
    """
    The full model. Input: noisy image x_t, time t, caption tokens.
    Output: predicted velocity v (same shape as the image).
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        p, C, d = cfg.patch_size, cfg.channels, cfg.dim
        assert cfg.image_size % p == 0
        self.grid = cfg.image_size // p          # tokens per side
        num_tokens = self.grid * self.grid

        self.text_encoder = TextEncoder(cfg)

        # Image -> tokens: each p x p patch of C channels is flattened and
        # projected to a `dim`-sized vector.
        self.patch_embed = nn.Linear(C * p * p, d)
        # Learned position embedding: one vector per token position so the
        # model knows *where* in the 16x16 grid each token is.
        self.pos_emb = nn.Parameter(torch.randn(1, num_tokens, d) * 0.02)

        self.time_embed = TimestepEmbedder(d, cfg.activation)
        self.text_pool_proj = nn.Linear(cfg.text_dim, d)

        self.blocks = nn.ModuleList([DiTBlock(cfg) for _ in range(cfg.depth)])

        # Final layer: modulated LayerNorm, then project each token back to a patch.
        self.final_norm = nn.LayerNorm(d, elementwise_affine=False)
        self.final_adaLN = nn.Sequential(nn.SiLU(), nn.Linear(d, 2 * d))
        self.final_proj = nn.Linear(d, C * p * p)
        for layer in (self.final_adaLN[1], self.final_proj):  # start by predicting 0
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    # ---- (B, C, H, W) <-> (B, N, C*p*p) -------------------------------------
    def patchify(self, img):
        B, C, H, W = img.shape
        p, g = self.cfg.patch_size, self.grid
        x = img.reshape(B, C, g, p, g, p)                  # split H and W into (grid, patch)
        x = x.permute(0, 2, 4, 1, 3, 5)                    # (B, g, g, C, p, p)
        return x.reshape(B, g * g, C * p * p)

    def unpatchify(self, x):
        B = x.shape[0]
        p, g, C = self.cfg.patch_size, self.grid, self.cfg.channels
        x = x.reshape(B, g, g, C, p, p).permute(0, 3, 1, 4, 2, 5)  # (B, C, g, p, g, p)
        return x.reshape(B, C, g * p, g * p)

    def forward(self, x_t, t, tokens):
        text, text_pooled, text_mask = self.text_encoder(tokens)

        # Global conditioning vector: "how noisy is it" + "roughly what is it"
        c = self.time_embed(t) + self.text_pool_proj(text_pooled)   # (B, dim)

        x = self.patch_embed(self.patchify(x_t)) + self.pos_emb      # (B, N, dim)
        for block in self.blocks:
            x = block(x, c, text, text_mask)

        shift, scale = self.final_adaLN(c).chunk(2, dim=-1)
        x = self.final_proj(modulate(self.final_norm(x), shift, scale))
        return self.unpatchify(x)                                    # (B, C, H, W)


# =============================================================================
# Training objective and sampler (flow matching)
# =============================================================================

def flow_matching_loss(model, x0, tokens):
    """
    One training step's loss.
      1. pick a random time t for each image
      2. mix image and noise:  x_t = (1-t) x0 + t noise
      3. ask the model for the velocity, compare with the true one (noise - x0)
    """
    B = x0.shape[0]
    # t ~ logit-normal: sigmoid of a standard normal. Concentrates training on
    # the middle noise levels, which are the hardest and most useful
    # (trick from Stable Diffusion 3). Plain torch.rand(B) also works.
    t = torch.sigmoid(torch.randn(B, device=x0.device))
    noise = torch.randn_like(x0)
    t_ = t[:, None, None, None]
    x_t = (1 - t_) * x0 + t_ * noise
    v_target = noise - x0
    v_pred = model(x_t, t, tokens)
    return ((v_pred.float() - v_target) ** 2).mean()


@torch.no_grad()
def sample(model, tokens, steps=50, cfg_scale=4.0, generator=None):
    """
    Generate images for a batch of tokenized captions.

    Euler integration of the learned velocity field from t=1 (noise) to t=0 (image):
        x_{t - dt} = x_t - dt * v(x_t, t)

    Classifier-free guidance (CFG): during training the caption was sometimes
    dropped, so the model also knows how to denoise *without* a caption. At each
    step we compute both predictions and push away from the unconditional one:
        v = v_uncond + cfg_scale * (v_cond - v_uncond)
    cfg_scale = 1 means no guidance; higher values follow the prompt more strongly.
    """
    cfg = model.cfg
    B = tokens.shape[0]
    device = tokens.device
    x = torch.randn(B, cfg.channels, cfg.image_size, cfg.image_size, device=device, generator=generator)

    empty = torch.full_like(tokens, PAD)
    empty[:, 0] = BOS
    both_tokens = torch.cat([tokens, empty])          # run cond + uncond as one batch

    ts = torch.linspace(1.0, 0.0, steps + 1, device=device)
    for i in range(steps):
        t, t_next = ts[i], ts[i + 1]
        v_both = model(torch.cat([x, x]), t.expand(2 * B), both_tokens).float()
        v_cond, v_uncond = v_both.chunk(2)
        v = v_uncond + cfg_scale * (v_cond - v_uncond)
        x = x + (t_next - t) * v                      # t_next < t, so this steps towards the image
    return x


# =============================================================================
# Converting between dataset pixels and model tensors
# =============================================================================

def palette_to_rgba_table(palette_np):
    """
    The dataset stores each pixel as an index into a palette of RGB colours;
    index 0 means transparent. Build a lookup table index -> (r, g, b, a) in [-1, 1].
    Transparent pixels get RGB = 0 (mid grey) and alpha = -1.
    """
    rgb = torch.from_numpy(palette_np).float() / 127.5 - 1.0         # (P, 3)
    alpha = torch.ones(len(rgb), 1)
    table = torch.cat([rgb, alpha], dim=1)
    table[0] = torch.tensor([0.0, 0.0, 0.0, -1.0])
    return table


def tensor_to_rgba_uint8(x):
    """(B, 4, H, W) in [-1,1] -> (B, H, W, 4) uint8 numpy, with hard alpha (pixel art has no soft edges)."""
    x = x.clamp(-1, 1)
    rgb = ((x[:, :3] + 1) * 127.5).round()
    alpha = (x[:, 3:] > 0).float() * 255
    img = torch.cat([rgb, alpha], dim=1) * (alpha > 0)   # zero out colour of transparent pixels
    return img.permute(0, 2, 3, 1).to(torch.uint8).cpu().numpy()


def save_grid(images, path, scale=8, cols=None, background=None):
    """
    Save a list/array of (H, W, 4) uint8 sprites as one PNG, upscaled with
    nearest-neighbour so the pixels stay sharp. background=None keeps transparency,
    or pass an (r, g, b) tuple to composite onto a solid colour.
    """
    from PIL import Image
    n = len(images)
    cols = cols or math.ceil(math.sqrt(n))
    rows = math.ceil(n / cols)
    h, w = images[0].shape[:2]
    pad = 1 if n > 1 else 0   # 1px gap between sprites; none for a single sprite
    sheet = Image.new("RGBA", (cols * (w + pad) + pad, rows * (h + pad) + pad),
                      (0, 0, 0, 0) if background is None else (*background, 255))
    for i, img in enumerate(images):
        tile = Image.fromarray(img, "RGBA")
        r, c = divmod(i, cols)
        sheet.alpha_composite(tile, (pad + c * (w + pad), pad + r * (h + pad)))
    sheet = sheet.resize((sheet.width * scale, sheet.height * scale), Image.NEAREST)
    sheet.save(path)


def count_params(module):
    return sum(p.numel() for p in module.parameters())


def load_checkpoint(path, map_location=None):
    """
    torch.load with the safe weights_only loader, plus the NumPy scalar types that
    older checkpoints contain (train.py used to store the learning rate as a
    numpy.float64 inside the optimizer state).
    """
    import numpy as np
    allowed = [np._core.multiarray.scalar, np.dtype, type(np.dtype(np.float64))]
    with torch.serialization.safe_globals(allowed):
        return torch.load(path, map_location=map_location, weights_only=True)


# =============================================================================
# int8 export (small model file for inference only)
# =============================================================================

def quantize_state_dict_int8(state_dict):
    """
    Weight-only int8 quantization: every float tensor with >= 2 dims (Linear /
    Embedding / conv weights) becomes int8 values + one fp32 scale per output row,
    symmetric around 0. Small 1D tensors (biases, norms) are kept as they are.
    ~4x smaller than fp32, with practically no visible difference in samples.
    """
    out = {}
    for name, t in state_dict.items():
        if t.is_floating_point() and t.dim() >= 2:
            w = t.float().reshape(t.shape[0], -1)
            scale = (w.abs().amax(dim=1, keepdim=True) / 127).clamp(min=1e-12)
            q = (w / scale).round().clamp(-127, 127).to(torch.int8)
            out[name] = {"q": q.reshape(t.shape).cpu(), "scale": scale.squeeze(1).cpu()}
        else:
            out[name] = t.cpu()
    return out


def dequantize_state_dict_int8(qstate):
    """Inverse of quantize_state_dict_int8 -> ordinary fp32 state dict."""
    out = {}
    for name, v in qstate.items():
        if isinstance(v, dict):
            shape = (-1,) + (1,) * (v["q"].dim() - 1)
            out[name] = v["q"].float() * v["scale"].view(shape)
        else:
            out[name] = v
    return out
