"""Convert the released checkpoints to one MLX folder: LoRA merged into the backbone, large matrices quantized to int4 (the
language model and the heads) or int8 (the vision tower, CLIP and the decoders, which int4 visibly changes).

    python convert_mlx.py --weights weights --out weights/mlx-int4

The folder then holds everything the pipeline reads (the public models are needed only here). Use it with `--device mlx`.
"""
import argparse
import glob
import json
import os
import re
import shutil

import mlx.core as mx
import torch
from huggingface_hub import snapshot_download

from jeveration import config
from jeveration.tokenizer import _fetch

GROUP_SIZE = 64
INT8 = ("visual.", "clip.", "decoder.", "source_decoder.")


def rename(name):
    """a parameter name of the PyTorch modules -> its name in jeveration/mlx_model.py"""
    for a, b in ((r"^model\.language_model\.", "lm."), (r"^model\.visual\.", "visual."), (r"\.merger\.", "."),
                 (r"patch_embed\.proj\.", "patch_embed."), (r"^(visual\.blocks\.\d+)\.(attn|mlp)\.", r"\1."),
                 (r"\.attn\.in_proj_", ".qkv."), (r"\.attn\.out_proj\.", ".proj."), (r"\.mlp\.(c_fc|c_proj)\.", r".\1."),
                 (r"^clip\.transformer\.resblocks\.", "clip.blocks."), (r"\.ffn\.0\.", ".ffn."),
                 (r"\b(net|mlp|cond_in|dense_heads\.\w+)\.(\d)\.", r"\1.layers.\2.")):
        name = re.sub(a, b, name)
    return name


def layout(name, w):
    """PyTorch's weight layout -> MLX's"""
    if name.startswith("lm.") and name.endswith("norm.weight") and not name.endswith("linear_attn.norm.weight"):
        return w.astype(mx.float32) + 1                           # Qwen3.5 stores these scales minus one
    if name.endswith("conv1d.weight"):
        return w.moveaxis(2, 1)
    if name.endswith((".ffn.weight", "patch_embed.weight")):      # convolutions over whole patches: linear layers here
        return w.reshape(w.shape[0], -1)
    return w.transpose(0, 2, 3, 1) if w.ndim == 4 else w


def quantizable(name, w):
    return (name.endswith(".weight") and w.ndim == 2 and w.size > 2 ** 19 and w.shape[-1] % GROUP_SIZE == 0
            and "pos_embed" not in name)


def load_pt(path, key):
    ck = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    return ck, {k: mx.array(v.numpy()) for k, v in ck[key].items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", default="weights", help="folder with jeveration.pt, decoder512.pt and source_decoder512.pt")
    ap.add_argument("--out", default="weights/mlx-int4")
    ap.add_argument("--bits", type=int, default=4, choices=[4, 8, 16], help="16: bfloat16, not quantized")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    out = {}

    def add(name, w):
        name = rename(name)
        w = layout(name, w)
        if a.bits < 16 and quantizable(name, w):
            base, bits = name[: -len("weight")], 8 if name.startswith(INT8) else a.bits
            out[name], out[base + "scales"], out[base + "biases"] = mx.quantize(w.astype(mx.float32), GROUP_SIZE, bits)
            out[base + "scales"], out[base + "biases"] = (out[base + k].astype(mx.bfloat16) for k in ("scales", "biases"))
            mx.eval(out[name], out[base + "scales"], out[base + "biases"])
        else:
            out[name] = w.astype(mx.float32 if name.endswith("A_log") or name.startswith("codebook") else mx.bfloat16)
            mx.eval(out[name])

    ck, sd = load_pt(os.path.join(a.weights, "jeveration.pt"), "ema")
    lora = {k: sd.pop(k) for k in list(sd) if k.endswith((".lora_A", ".lora_B"))}
    for k, v in sd.items():
        add(k, v)
    backbone = snapshot_download(config.BACKBONE[0], revision=config.BACKBONE[1])
    for shard in sorted(glob.glob(os.path.join(backbone, "*.safetensors"))):
        for k, w in mx.load(shard).items():
            if k.startswith("mtp."):
                continue
            module = k.replace("model.language_model.", "lm.").removesuffix(".weight")
            if module + ".lora_A" in lora:                        # alpha = rank, so the scale is 1
                w = w.astype(mx.float32) + lora.pop(module + ".lora_B") @ lora.pop(module + ".lora_A")
            add(k, w)
    assert not lora, f"adapters without a layer: {list(lora)[:3]}"

    codebook = mx.load(_fetch(None, config.TATITOK, "model.safetensors"))["quantize.embedding.weight"]
    mean, std = (mx.array(ck[k].float().numpy()).reshape(1, -1) for k in ("lat_mean", "lat_std"))
    add("codebook", codebook)
    add("codebook_std", (codebook.astype(mx.float16).astype(mx.float32) - mean) / std)      # half precision, as in training
    for k, v in mx.load(_fetch(None, config.CLIP_TEXT, "open_clip_model.safetensors")).items():
        if not k.startswith("visual.") and k not in ("logit_scale", "text_projection"):
            add("clip." + k, v)
    for name, file in (("decoder", "decoder512.pt"), ("source_decoder", "source_decoder512.pt")):
        for k, v in load_pt(os.path.join(a.weights, file), "ema_plain")[1].items():
            add(f"{name}.{k}", v)

    mx.save_safetensors(os.path.join(a.out, "model.safetensors"), out, metadata={"format": "mlx"})
    for f in glob.glob(os.path.join(backbone, "*")):
        if os.path.basename(f) in ("merges.txt", "vocab.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
            shutil.copy(f, a.out)
    cfg = json.load(open(os.path.join(backbone, "config.json")))
    cfg["quantization"] = None if a.bits == 16 else {"group_size": GROUP_SIZE, "bits": a.bits, "int8": INT8}
    json.dump(cfg, open(os.path.join(a.out, "config.json"), "w"), indent=1)
    print(f"{a.out}: {sum(v.nbytes for v in out.values()) / 1e9:.2f} GB")


if __name__ == "__main__":
    main()
