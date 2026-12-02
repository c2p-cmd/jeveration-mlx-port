"""The networks of Jeveration in MLX: backbone, vision tower, image head, dense heads, CLIP text tower and the two decoders.

Parameter names follow the PyTorch modules they mirror; convert_mlx.py lists the few differences. The LoRA adapters are
merged into the backbone's weights at conversion.
"""
import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.qwen3_5 import Qwen3_5TextModel, TextModelArgs

from . import config


def attend(q, k, v, heads, mask=None):
    """[B, N, W] each -> [B, N, W]: multi-head attention"""
    b, n, w = q.shape
    q, k, v = (t.reshape(b, n, heads, -1).transpose(0, 2, 1, 3) for t in (q, k, v))
    return mx.fast.scaled_dot_product_attention(q, k, v, scale=(w // heads) ** -0.5, mask=mask).transpose(0, 2, 1, 3).reshape(b, n, w)


def rotate(x, cos, sin):
    """rotary embedding of the first 2 * cos.shape[-1] channels of x; the rest pass through"""
    d = cos.shape[-1]
    a, b, rest = x[..., :d], x[..., d:2 * d], x[..., 2 * d:]
    return mx.concatenate([a * cos - b * sin, b * cos + a * sin, rest], -1).astype(x.dtype)


# ---- backbone ----------------------------------------------------------------------------------------------------------------
class MRope:
    """mlx-lm's attention calls rope(x); this one uses the (t, h, w) positions set for the current forward pass"""

    def __init__(self, args):
        dim = int(args.head_dim * args.partial_rotary_factor)
        self.freqs = args.rope_theta ** (-mx.arange(0, dim, 2).astype(mx.float32) / dim)
        section = args.rope_parameters["mrope_section"]
        # interleaved layout: frequency i is driven by axis i % 3, as far as that axis's section reaches
        self.axis = mx.array([i % 3 if i < 3 * section[i % 3] else 0 for i in range(dim // 2)])

    def set(self, pos):
        ang = mx.take(pos.astype(mx.float32), self.axis, axis=0).transpose(1, 2, 0) * self.freqs       # [B, L, dim / 2]
        self.cos, self.sin = mx.cos(ang)[:, None], mx.sin(ang)[:, None]

    def __call__(self, x):
        return rotate(x, self.cos, self.sin)


class Backbone(Qwen3_5TextModel):
    def __init__(self, text_config):
        args = TextModelArgs.from_dict(text_config)
        super().__init__(args)
        self._rope = MRope(args)
        for layer in self.layers:
            if not layer.is_linear:
                layer.self_attn.rope = self._rope

    def __call__(self, x, mask, n_decision, pos=None):
        """see backbone.backbone_forward: x [B, L, H], mask [B, L] (1 = real), pos [3, B, L]"""
        b, n = x.shape[:2]
        i = mx.arange(n)
        self._rope.set(mx.broadcast_to(i, (3, b, n)) if pos is None else pos)
        decision = i >= n - n_decision
        real = mask.astype(mx.bool_)
        see = (i[None] <= i[:, None]) | (decision[None] & decision[:, None])
        # a padding position sees itself: a row that sees nothing gives NaN
        full = ((see[None] & real[:, None]) | mx.eye(n, dtype=mx.bool_))[:, None]
        linear = None if real.all().item() else real
        for layer in self.layers:
            x = layer(x, mask=linear if layer.is_linear else full)
        return self.norm(x)


# ---- vision tower ------------------------------------------------------------------------------------------------------------
class VisionBlock(nn.Module):
    def __init__(self, width, hidden, heads):
        super().__init__()
        self.heads = heads
        self.norm1, self.norm2 = nn.LayerNorm(width, eps=1e-6), nn.LayerNorm(width, eps=1e-6)
        self.qkv, self.proj = nn.Linear(width, 3 * width), nn.Linear(width, width)
        self.linear_fc1, self.linear_fc2 = nn.Linear(width, hidden), nn.Linear(hidden, width)

    def __call__(self, x, cos, sin):
        b, n, w = x.shape
        q, k, v = mx.split(self.qkv(self.norm1(x)), 3, -1)
        q, k = (rotate(t.reshape(b, n, self.heads, -1), cos, sin).reshape(b, n, w) for t in (q, k))
        x = x + self.proj(attend(q, k, v, self.heads))
        return x + self.linear_fc2(nn.gelu_approx(self.linear_fc1(self.norm2(x))))


class Vision(nn.Module):
    def __init__(self, c):
        super().__init__()
        w, self.merge = c["hidden_size"], c["spatial_merge_size"] ** 2
        self.head_dim = w // c["num_heads"]
        self.patch_embed = nn.Linear(c["in_channels"] * c["temporal_patch_size"] * c["patch_size"] ** 2, w)
        self.pos_embed = nn.Embedding(c["num_position_embeddings"], w)
        self.blocks = [VisionBlock(w, c["intermediate_size"], c["num_heads"]) for _ in range(c["depth"])]
        self.norm = nn.LayerNorm(w, eps=1e-6)
        self.linear_fc1, self.linear_fc2 = nn.Linear(w * self.merge, w * self.merge), nn.Linear(w * self.merge, c["out_hidden_size"])

    def __call__(self, patches, idx, weights, pos):
        """patches [B, P, C]; for one image: idx, weights [4, P] (interpolation of pos_embed) and pos [P, 2] (row, column)
        -> visual tokens [B, P / merge^2, out]"""
        b, p = patches.shape[:2]
        dtype = self.norm.weight.dtype
        x = self.patch_embed(patches.astype(dtype)) + (self.pos_embed(idx) * weights[..., None]).sum(0).astype(dtype)
        d = self.head_dim // 2
        freqs = 10000.0 ** (-mx.arange(0, d, 2).astype(mx.float32) / d)
        ang = (pos[..., None] * freqs).reshape(p, 1, d)                             # [P, 1 (heads), head_dim / 2]
        cos, sin = mx.cos(ang), mx.sin(ang)
        for blk in self.blocks:
            x = blk(x, cos, sin)
        return self.linear_fc2(nn.gelu(self.linear_fc1(self.norm(x).reshape(b, p // self.merge, -1))))


# ---- image head and dense heads (heads.py, model.py) -------------------------------------------------------------------------
def sinusoid(t, dim):
    half = dim // 2
    ang = t[:, None] * mx.exp(-mx.log(mx.array(10000.0)) * mx.arange(half) / half)[None]
    return mx.concatenate([mx.sin(ang), mx.cos(ang)], 1)


def mlp(a, b, c):
    return nn.Sequential(nn.Linear(a, b), nn.SiLU(), nn.Linear(b, c))


class HeadBlock(nn.Module):
    def __init__(self, width, heads, cdim):
        super().__init__()
        self.heads = heads
        self.norm = nn.LayerNorm(width, eps=1e-6, affine=False)
        self.qkv, self.proj = nn.Linear(width, 3 * width), nn.Linear(width, width)
        self.mlp = nn.Sequential(nn.Linear(width, 4 * width), nn.gelu_approx, nn.Linear(4 * width, width))
        self.ada = nn.Linear(cdim, 6 * width)

    def __call__(self, x, c):
        sh1, sc1, g1, sh2, sc2, g2 = mx.split(self.ada(nn.silu(c))[:, None], 6, -1)
        q, k, v = mx.split(self.qkv(self.norm(x) * (1 + sc1) + sh1), 3, -1)
        x = x + g1 * self.proj(attend(q, k, v, self.heads))
        return x + g2 * self.mlp(self.norm(x) * (1 + sc2) + sh2)


class ImageHead(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        w, cdim = config.HEAD_WIDTH, config.COND_DIM
        self.inp, self.zin = nn.Linear(hidden, w), nn.Linear(config.CODE_DIM, w)
        self.pos = mx.zeros((config.NUM_CODES, w))
        self.blocks = [HeadBlock(w, config.HEAD_HEADS, cdim) for _ in range(config.HEAD_DEPTH)]
        self.nf = nn.LayerNorm(w, eps=1e-6, affine=False)
        self.ada_f, self.out = nn.Linear(cdim, 2 * w), nn.Linear(w, config.CODE_DIM)

    def __call__(self, hq, state, c):
        x = self.inp(hq) + self.zin(state) + self.pos
        for blk in self.blocks:
            x = blk(x, c)
        sh, sc = mx.split(self.ada_f(nn.silu(c))[:, None], 2, -1)
        u = self.nf(x) * (1 + sc) + sh
        return self.out(u), u


# ---- CLIP text tower and decoders (tokenizer.py) -----------------------------------------------------------------------------
class Block(nn.Module):
    """pre-norm transformer block of CLIP and TA-TiTok"""

    def __init__(self, width, heads, act):
        super().__init__()
        self.heads, self.act = heads, act
        self.ln_1, self.ln_2 = nn.LayerNorm(width), nn.LayerNorm(width)
        self.qkv, self.proj = nn.Linear(width, 3 * width), nn.Linear(width, width)
        self.c_fc, self.c_proj = nn.Linear(width, 4 * width), nn.Linear(4 * width, width)

    def __call__(self, x, mask=None):
        x = x + self.proj(attend(*mx.split(self.qkv(self.ln_1(x)), 3, -1), self.heads, mask))
        return x + self.c_proj(self.act(self.c_fc(self.ln_2(x))))


class ClipText(nn.Module):
    def __init__(self, width=768, heads=12, depth=12, vocab=49408, length=77):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab, width)
        self.positional_embedding = mx.zeros((length, width))
        self.blocks = [Block(width, heads, nn.gelu_fast_approx) for _ in range(depth)]          # QuickGELU
        self.ln_final = nn.LayerNorm(width)

    def __call__(self, ids):
        x = self.token_embedding(ids) + self.positional_embedding
        for blk in self.blocks:
            x = blk(x, "causal")
        return self.ln_final(x)


class Decoder(nn.Module):
    """TA-TiTok's text-aware decoder; with source=True, the gated branch that reads the source image"""

    def __init__(self, source=False, width=1024, heads=16, depth=24, patch=16, gate_every=4):
        super().__init__()
        self.grid, self.patch, self.gate_every = config.IMAGE_SIZE // patch, patch, gate_every
        self.decoder_embed = nn.Linear(config.CODE_DIM, width)
        self.class_embedding = mx.zeros((1, width))
        self.mask_token = mx.zeros((1, 1, width))
        self.positional_embedding = mx.zeros((self.grid ** 2 + 1, width))
        self.latent_token_positional_embedding = mx.zeros((config.NUM_CODES, width))
        self.text_guidance_proj = nn.Linear(768, width)
        self.text_guidance_positional_embedding = mx.zeros((77, width))
        self.ln_pre, self.ln_post = nn.LayerNorm(width), nn.LayerNorm(width)
        self.transformer = [Block(width, heads, nn.gelu) for _ in range(depth)]
        self.ffn = nn.Linear(width, patch * patch * 3)                                          # a 1 x 1 convolution
        self.conv_out = nn.Conv2d(3, 3, 3, padding=1)
        if source:
            self.cond_in = nn.Sequential(nn.Conv2d(3, 64, 3, 2, 1), nn.GELU(), nn.Conv2d(64, 128, 3, 2, 1), nn.GELU(),
                                         nn.Conv2d(128, 256, 3, 2, 1), nn.GELU(), nn.Conv2d(256, width, 2, 2))
            self.cond_task = nn.Embedding(5, width)
            self.cond_gates = [{"gx": nn.Linear(width, 1), "gc": nn.Linear(width, 1), "proj": nn.Linear(width, width)}
                               for _ in range(depth // gate_every)]

    def __call__(self, z, text, source=None, task=None):
        """z [B, N, C] code vectors, text [B, 77, 768], source [B, 512, 512, 3] in [0, 1], task [B] -> image [B, 512, 512, 3]"""
        b, g, p = z.shape[0], self.grid, self.patch
        dtype = self.ln_pre.weight.dtype
        end = 1 + g * g                                                                         # class token, then the patches
        mask = mx.concatenate([self.class_embedding[None], mx.repeat(self.mask_token, g * g, 1)], 1) + self.positional_embedding
        x = mx.concatenate([mx.repeat(mask, b, 0), self.decoder_embed(z.astype(dtype)) + self.latent_token_positional_embedding,
                            self.text_guidance_proj(text.astype(dtype)) + self.text_guidance_positional_embedding], 1)
        x = self.ln_pre(x)
        if source is not None:
            ce = self.cond_in(source.astype(dtype)).reshape(b, g * g, -1) + self.cond_task(task)[:, None]
        for i, blk in enumerate(self.transformer):
            x_in, x = x, blk(x)
            if source is not None and (i + 1) % self.gate_every == 0:
                m = self.cond_gates[i // self.gate_every]
                h = x[:, 1:end] * (1 - mx.sigmoid(m["gx"](x_in[:, 1:end]))) + mx.sigmoid(m["gc"](ce)) * m["proj"](ce)
                x = mx.concatenate([x[:, :1], h, x[:, end:]], 1)
        x = self.ffn(self.ln_post(x[:, 1:end])).reshape(b, g, g, p, p, 3)
        return self.conv_out(x.transpose(0, 1, 3, 2, 4, 5).reshape(b, g * p, g * p, 3))


# ---- everything --------------------------------------------------------------------------------------------------------------
class JeverationMLX(nn.Module):
    def __init__(self, backbone_config):
        """backbone_config: Qwen3.5-4B's config.json"""
        super().__init__()
        self.lm, self.visual = Backbone(backbone_config["text_config"]), Vision(backbone_config["vision_config"])
        hidden, d, k = backbone_config["text_config"]["hidden_size"], config.CODE_DIM, config.CODEBOOK_SIZE
        # image decisions
        self.z_in = nn.Linear(d, hidden)
        self.z_pos = mx.zeros((config.NUM_CODES, hidden))
        self.mask_emb = mx.zeros((d,))
        self.t_mlp, self.h_mlp = ({"net": mlp(config.TIME_DIM, hidden, hidden)} for _ in range(2))
        self.cond = {"net": mlp(5 * config.TIME_DIM, config.COND_DIM, config.COND_DIM)}
        self.head = ImageHead(hidden)
        self.code_head, self.code_wide = nn.Linear(d, k), nn.Linear(config.HEAD_WIDTH, k)
        # dense decisions
        n = (config.DENSE_INPUT_HW[0] // config.DENSE_CELL) * (config.DENSE_INPUT_HW[1] // config.DENSE_CELL)
        self.dense_queries = mx.zeros((n, hidden))
        self.dense_q_vis = nn.Linear(hidden, hidden)
        self.dense_heads = {t: mlp(hidden, config.DENSE_HEAD_WIDTH, (2 * config.DENSE_SUB) ** 2 * config.DENSE_CHANNELS[t])
                            for t in config.DENSE_TASKS}
        # codes to pixels
        self.codebook, self.codebook_std = mx.zeros((k, d)), mx.zeros((k, d))
        self.clip = ClipText()
        self.decoder, self.source_decoder = Decoder(), Decoder(source=True)

    def code_logits(self, emb, mask, state, t, pos=None):
        """model.Jeveration.code_logits on an embedded prefix emb [B, L, H] with mask [B, L] and positions pos [3, B, L]"""
        dtype, n = emb.dtype, state.shape[1]
        zero, one = mx.zeros_like(t), mx.ones_like(t)
        f = lambda v: sinusoid(v, config.TIME_DIM)                                              # noqa: E731
        tc = self.t_mlp["net"](f(t).astype(dtype)) + self.h_mlp["net"](f(zero).astype(dtype))
        c = self.cond["net"](mx.concatenate([f(v) for v in (t, zero, zero, zero, one)], 1).astype(dtype))
        state = state.astype(dtype)
        x = mx.concatenate([emb, self.z_in(state) + self.z_pos + tc[:, None]], 1)
        if pos is not None:            # the decision tokens' rotary positions continue after the prefix, text-like
            cont = pos[:, :, -1].max(0)[:, None] + 1 + mx.arange(n)
            pos = mx.concatenate([pos, mx.broadcast_to(cont, (3, *cont.shape))], 2)
        mask = mx.concatenate([mask, mx.ones((mask.shape[0], n), mask.dtype)], 1)
        proj, u = self.head(self.lm(x, mask, n, pos)[:, -n:], state, c)
        return self.code_head(proj).astype(mx.float32) + self.code_wide(u).astype(mx.float32)

    def dense_raw(self, emb, mask, pos, vis, grid, img_start, tasks):
        """model.Jeveration.dense_states and the task heads: row i is read by the head of tasks[i] -> list of [1, gh*gw, out]"""
        (gh, gw), b = grid, emb.shape[0]
        q = self.dense_queries[None] + self.dense_q_vis(vis)
        cell = mx.arange(gh * gw)
        t = mx.broadcast_to((pos[:, :, -1].max(0) + 1)[:, None], (b, gh * gw))
        cells = mx.stack([t, mx.broadcast_to(img_start + cell // gw, t.shape), mx.broadcast_to(img_start + cell % gw, t.shape)])
        mask = mx.concatenate([mask, mx.ones((b, gh * gw), mask.dtype)], 1)
        h = self.lm(mx.concatenate([emb, q.astype(emb.dtype)], 1), mask, gh * gw, mx.concatenate([pos, cells], 2))[:, -gh * gw:]
        return [self.dense_heads[task](h[i:i + 1]) for i, task in enumerate(tasks)]

    def decode(self, codes, clip_ids, source=None, task=None):
        """codes [B, N] -> images [B, 512, 512, 3], float32, not clamped"""
        decoder = self.decoder if source is None else self.source_decoder
        return decoder(self.codebook[codes], self.clip(clip_ids), source, task).astype(mx.float32)
