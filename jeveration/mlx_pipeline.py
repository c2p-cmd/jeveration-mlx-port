"""JeverationPipeline on MLX (Apple silicon), from a folder written by convert_mlx.py.

The networks run in MLX. Tokenization, the random draws and the dense maps' assembly reuse the PyTorch code on the CPU, so a
seed draws the same random state as the PyTorch pipeline with device="cpu".
"""
import json
import os
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import open_clip
import torch
import torch.nn.functional as F
from transformers.vision_utils import get_vision_bilinear_indices_and_weights, get_vision_position_ids

from . import config
from .backbone import load_text_tokenizer
from .dense import assemble, resize_for_vision, to_predictions
from .images import to_uint8
from .mlx_model import JeverationMLX
from .pipeline import JeverationPipeline, source_to_unit
from .prompts import PromptTokenizer, SourcePromptTokenizer, build_prefix, patchify
from .random_state import sample_random_state


def to_mx(t):
    return mx.array(t.numpy())


def to_torch(a):
    return torch.from_numpy(np.array(a.astype(mx.float32) if a.dtype == mx.bfloat16 else a))


class MLXPipeline(JeverationPipeline):
    """text_to_image, image_to_image and dense_predict as in JeverationPipeline"""

    def __init__(self, folder):
        self.device = torch.device("cpu")                        # of the generators and of the pre- and post-processing
        cfg = json.load(open(os.path.join(folder, "config.json")))
        weights = mx.load(os.path.join(folder, "model.safetensors"))
        self.model = JeverationMLX(cfg)
        q = cfg["quantization"]
        if q:
            def bits(path, m):
                return f"{path}.scales" in weights and {"group_size": q["group_size"], "bits": 8 if path.startswith(tuple(q["int8"])) else q["bits"]}
            nn.quantize(self.model, class_predicate=bits)
        self.model.load_weights(list(weights.items()))
        self.model.eval()
        mx.eval(self.model.parameters())
        tok = load_text_tokenizer(folder)
        self.ptok, self.sptok = PromptTokenizer(tok), SourcePromptTokenizer(tok)
        self.clip_tokenizer = open_clip.get_tokenizer(config.CLIP_ARCH)
        self.vision_config = SimpleNamespace(**cfg["vision_config"])
        self.mask_emb, self.codebook_std = to_torch(self.model.mask_emb), to_torch(self.model.codebook_std)
        # what prompts.build_prefix reads of the language model
        embed = lambda ids: to_torch(self.model.lm.embed_tokens(to_mx(ids)))                    # noqa: E731
        embed.weight = torch.empty(0)
        self._lm = SimpleNamespace(embed_tokens=embed)

    def _vision(self, x):
        """prompts.vision_tokens: uint8 [B, H, W, 3] -> visual tokens [B, gh*gw, hidden] (MLX), (gh, gw)"""
        c = self.vision_config
        patches, thw = patchify(SimpleNamespace(config=c), x)
        idx, w = get_vision_bilinear_indices_and_weights(thw[:1], int(c.num_position_embeddings ** 0.5), c.spatial_merge_size)
        pos = get_vision_position_ids(thw[:1], c.spatial_merge_size)
        vis = self.model.visual(to_mx(patches.reshape(x.shape[0], -1, patches.shape[-1])), to_mx(idx), to_mx(w), to_mx(pos))
        cell = c.patch_size * c.spatial_merge_size
        return vis, (x.shape[1] // cell, x.shape[2] // cell)

    def _prefix(self, vis, grid, instr_ids):
        emb, mask, pos = build_prefix(self._lm, self.sptok, to_torch(vis), grid, instr_ids)
        return to_mx(emb).astype(vis.dtype), to_mx(mask), to_mx(pos)

    def _sample(self, emb, mask, pos, generator):
        b = emb.shape[0]
        state, t = sample_random_state(self.mask_emb, self.codebook_std, b, generator)
        probs = torch.softmax(to_torch(self.model.code_logits(emb, mask, to_mx(state), to_mx(t), pos)), -1)
        return torch.multinomial(probs.view(-1, probs.shape[-1]), 1, generator=generator).view(b, -1)

    def _decode(self, codes, texts, *source):
        images = self.model.decode(to_mx(codes), to_mx(self.clip_tokenizer(texts)), *source)
        return to_uint8(to_torch(images).permute(0, 3, 1, 2))

    def text_to_image(self, prompts, generator=None, return_codes=False):
        ids, mask = self.ptok(prompts)
        codes = self._sample(self.model.lm.embed_tokens(to_mx(ids)), to_mx(mask), None, generator)
        images = self._decode(codes, prompts)
        return (images, codes) if return_codes else images

    def source_to_image(self, sources, instructions, decoder_texts, decoder_tasks, generator=None, return_codes=False):
        src = torch.from_numpy(np.array(sources, dtype=np.uint8))
        assert src.dim() == 4 and tuple(src.shape[1:]) == (config.IMAGE_SIZE, config.IMAGE_SIZE, 3), tuple(src.shape)
        vis, grid = self._vision(src)
        codes = self._sample(*self._prefix(vis, grid, [self.sptok.encode(s) for s in instructions]), generator)
        images = self._decode(codes, decoder_texts, to_mx(source_to_unit(src).permute(0, 2, 3, 1).contiguous()), mx.array(decoder_tasks))
        return (images, codes) if return_codes else images

    def dense_predict(self, images, tasks=config.DENSE_TASKS, return_raw=False):
        im = torch.from_numpy(np.array(images, dtype=np.uint8))
        size, k = tuple(im.shape[1:3]), im.shape[0]
        vis, grid = self._vision(resize_for_vision(im))
        vis = mx.concatenate([vis] * len(tasks))
        rows = [t for t in tasks for _ in range(k)]
        prefix = self._prefix(vis, grid, [self.sptok.encode(config.DENSE_INSTRUCTIONS[t], cut=False) for t in rows])
        raw = self.model.dense_raw(*prefix, vis, grid, len(self.sptok.head_ids), rows)
        out = {}
        for j, t in enumerate(tasks):
            o = assemble(to_torch(mx.concatenate(raw[j * k:(j + 1) * k])), *grid, config.DENSE_SUB, config.DENSE_CHANNELS[t])
            out[t] = F.interpolate(o, size=size, mode="bilinear", align_corners=False)
        return out if return_raw else {t: to_predictions(t, o) for t, o in out.items()}
