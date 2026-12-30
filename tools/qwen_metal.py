"""BF16 projections for the Qwen3.5-27B text encoder on Apple silicon."""

from pathlib import Path

import torch
from torch import nn

# Shapes are (output, input). The two 48-output recurrent gates stay on the CPU.
PROJECTIONS = frozenset(
    (
        (5120, 17408),
        (17408, 5120),
        (5120, 6144),
        (6144, 5120),
        (12288, 5120),
        (10240, 5120),
        (1024, 5120),
    )
)


class Projection(nn.Module):
    def __init__(self, weight, shader):
        super().__init__()
        self.weight = weight
        self.shader = shader

    def forward(self, x):
        if (
            self.weight.shape not in PROJECTIONS
            or self.weight.device.type != "mps"
            or x.ndim < 2
            or x.shape[-1] != self.weight.shape[1]
            or x.dtype != torch.bfloat16
            or self.weight.dtype != torch.bfloat16
            or not self.weight.is_contiguous()
        ):
            raise ValueError(
                "expected supported contiguous BF16 Qwen weights on MPS and matching BF16 features"
            )
        n, k = self.weight.shape
        m = x.numel() // k
        if not 1 <= m <= 32768:
            raise ValueError("invalid Qwen projection length")
        out = torch.empty((*x.shape[:-1], n), dtype=x.dtype, device="mps")
        self.shader.qwen_bf16(
            out,
            x.contiguous().to("mps"),
            self.weight,
            m,
            n,
            k,
            threads=(32 * (n // 8), (m + 7) // 8),
            group_size=(64, 1),
        )
        return out.cpu()


def install(layers):
    source = Path(__file__).with_name("qwen_bf16.metal").read_text(encoding="utf-8")
    shader = torch.mps.compile_shader(source)
    projected = []
    for layer in layers:
        keys = set()
        for name, op in list(layer.named_modules()):
            if (
                isinstance(op, nn.Linear)
                and op.bias is None
                and (op.out_features, op.in_features) in PROJECTIONS
            ):
                layer.set_submodule(name, Projection(op.weight, shader))
                keys.add(f"{name}.weight")
        projected.append(keys)
    return projected
