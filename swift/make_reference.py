"""Write what the Swift tests compare with, from the Python MLX port :

    python swift/make_reference.py weights/mlx-int4

Token ids go to swift/Tests/JeverationTests/tokens.json; one image's inputs and outputs to <folder>/swift_reference.safetensors.
"""
import json
import os
import sys

import mlx.core as mx

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from jeveration.mlx_pipeline import MLXPipeline, to_mx                    # noqa: E402
from jeveration.random_state import sample_random_state                   # noqa: E402

PROMPTS = ["A lone pine tree on a small island in a calm lake at dawn.", "", "  two   spaces\tand\na line break ",
           "It's the dragon’s “egg” in a teacup, 4K -- 1920x1080 (hdr)!!", "Crème brûlée, café and naïve ÉCLAIRS",
           "一只戴着红色围巾的柴犬 🐕‍🦺🔥", "Привет мир, 1234567890", "supercalifragilisticexpialidocious antidisestablishment",
           "a b c d e f g h " * 30]

pipe = MLXPipeline(sys.argv[1])
rows = [{"prompt": p, "qwen": pipe.ptok([p])[0][0].tolist(), "clip": pipe.clip_tokenizer([p])[0].tolist()} for p in PROMPTS]
with open(os.path.join(os.path.dirname(__file__), "Tests/JeverationTests/tokens.json"), "w", encoding="utf-8") as f:
    json.dump(rows, f, ensure_ascii=False)

prompt = PROMPTS[0]
ids, mask = pipe.ptok([prompt])
state, t = sample_random_state(pipe.mask_emb, pipe.codebook_std, 1, pipe.generator(0))
logits = pipe.model.code_logits(pipe.model.lm.embed_tokens(to_mx(ids)), to_mx(mask), to_mx(state), to_mx(t), None)
codes = logits.argmax(-1)
clip_ids = to_mx(pipe.clip_tokenizer([prompt]))
image = pipe.model.decode(codes, clip_ids)
mx.save_safetensors(os.path.join(sys.argv[1], "swift_reference.safetensors"),
                    {"ids": to_mx(ids).astype(mx.int32), "state": to_mx(state), "t": to_mx(t), "logits": logits,
                     "codes": codes.astype(mx.int32), "clip_ids": clip_ids.astype(mx.int32), "image": image})
