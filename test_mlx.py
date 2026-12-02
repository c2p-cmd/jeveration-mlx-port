"""The MLX backbone and vision tower against the PyTorch ones, in float32 on small random models (no downloads):

    python test_mlx.py
"""
import mlx.core as mx
import numpy as np
import torch
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig, Qwen3_5VisionConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextModel, Qwen3_5VisionModel

from convert_mlx import layout, rename
from jeveration.backbone import backbone_forward
from jeveration.mlx_model import Backbone, Vision
from jeveration.mlx_pipeline import MLXPipeline, to_mx, to_torch
from jeveration.prompts import vision_tokens
from types import SimpleNamespace


def load(model, state_dict, prefix):
    names = {k: rename(prefix + k) for k in state_dict}
    model.load_weights([(n.split(".", 1)[1], layout(n, to_mx(state_dict[k]))) for k, n in names.items()])


def check(name, a, b):
    err = ((a - b).norm() / b.norm()).item()
    print(f"{name}: relative error {err:.1e}")
    assert err < 1e-4, name


@torch.no_grad()
def main():
    torch.manual_seed(0)
    text = dict(hidden_size=128, intermediate_size=256, num_hidden_layers=8, num_attention_heads=4, num_key_value_heads=2, head_dim=64,
                vocab_size=100, linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=64, linear_value_head_dim=32,
                linear_conv_kernel_dim=4, rms_norm_eps=1e-6, full_attention_interval=4, tie_word_embeddings=True,
                layer_types=(["linear_attention"] * 3 + ["full_attention"]) * 2,
                rope_parameters=dict(rope_type="default", rope_theta=1e7, partial_rotary_factor=0.5, mrope_section=[6, 5, 5]))
    ref = Qwen3_5TextModel(Qwen3_5TextConfig(**text)).eval()
    for p in ref.parameters():                                   # the norms' scales are zero by default
        p.add_(0.05 * torch.randn_like(p))
    lm = Backbone(text)
    load(lm, ref.state_dict(), "model.language_model.")
    b, n, dec, pad = 2, 40, 12, 5
    x, mask = torch.randn(b, n, 128), torch.ones(b, n, dtype=torch.long)
    mask[1, :pad] = 0                                            # left padding
    pos = torch.arange(n).expand(3, b, n).clone()
    pos[1:, :, 8:24] = torch.stack([8 + torch.arange(16) // 4, 8 + torch.arange(16) % 4])[:, None]        # a 4 x 4 picture
    pos[0, :, 8:24] = 8
    for name, p in (("text positions", None), ("image positions", pos)):
        want = backbone_forward(ref, x, mask, dec, rope_pos=p)
        got = to_torch(lm(to_mx(x), to_mx(mask), dec, None if p is None else to_mx(p)))
        check(f"backbone, {name}", got[mask.bool()], want[mask.bool()])

    vision = dict(depth=2, hidden_size=64, intermediate_size=128, num_heads=4, out_hidden_size=48, num_position_embeddings=64,
                  patch_size=16, spatial_merge_size=2, temporal_patch_size=2, in_channels=3, hidden_act="gelu_pytorch_tanh")
    ref = Qwen3_5VisionModel(Qwen3_5VisionConfig(**vision)).eval()
    visual = Vision(vision)
    load(visual, ref.state_dict(), "model.visual.")
    pictures = torch.from_numpy(np.random.default_rng(0).integers(0, 256, (2, 96, 128, 3), dtype=np.uint8))
    got, grid = MLXPipeline._vision(SimpleNamespace(vision_config=SimpleNamespace(**vision), model=SimpleNamespace(visual=visual)), pictures)
    want, want_grid = vision_tokens(ref, pictures)
    assert grid == want_grid
    check("vision tower", to_torch(got), want)


if __name__ == "__main__":
    main()
