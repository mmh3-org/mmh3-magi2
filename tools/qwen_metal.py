"""BF16 projections and causal convolution for the Qwen3.5-27B text encoder."""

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
        prompt = x.contiguous().to("mps")
        # Bound the eight FP32 partials per element. The direct dot product
        # also avoids two packing passes for very short prompts.
        if 64 <= m <= 512:
            a = torch.empty_like(prompt)
            b = torch.empty_like(self.weight)
            partials = out.new_empty((8, m, n), dtype=torch.float32)
            for dst, src, rows, weight in ((a, prompt, m, 0), (b, self.weight, n, 1)):
                self.shader.qwen_pack(
                    dst,
                    src,
                    rows,
                    k,
                    weight,
                    threads=(rows * k // 4,),
                    group_size=(256,),
                )
            self.shader.qwen_partials(
                partials,
                a,
                b,
                m,
                n,
                k,
                threads=(n, (m + 15) // 16, 8),
                group_size=(32, 1, 1),
            )
            self.shader.qwen_reduce(
                out,
                partials,
                m * n,
                threads=(m * n,),
                group_size=(256,),
            )
            return out.cpu()
        self.shader.qwen_bf16(
            out,
            prompt,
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


class CausalConv1d(torch.overrides.TorchFunctionMode):
    """Route only the pinned Qwen linear attention's depthwise convolution to Metal."""

    def __init__(self):
        super().__init__()
        source = Path(__file__).with_name("qwen_conv.metal").read_text(encoding="utf-8")
        self.shader = torch.mps.compile_shader(source)

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        # Transformers calls F.conv1d with a weight tensor, bypassing the
        # module's forward method. A thread-local mode leaves other encoders alone.
        if (
            func is torch.conv1d
            and torch.is_inference_mode_enabled()
            and len(args) == 1
            and kwargs.keys() == {"weight", "bias", "padding", "groups"}
            and kwargs["bias"] is None
            and kwargs["padding"] == 3
            and kwargs["groups"] == 10240
        ):
            x, weight = args[0], kwargs["weight"]
            if (
                type(x) is torch.Tensor
                and type(weight) is torch.Tensor
                and x.layout == weight.layout == torch.strided
                and not x.is_nested
                and not weight.is_nested
                and x.ndim == 3
                and x.shape[:2] == (1, 10240)
                and 1 <= x.shape[-1] <= 32768
                and weight.shape == (10240, 1, 4)
                and x.dtype == weight.dtype == torch.bfloat16
                and x.device.type == weight.device.type == "cpu"
            ):
                rows = x.shape[-1]
                src = x.transpose(1, 2).contiguous().to("mps")
                out = src.new_empty((1, 10240, rows + 3))
                self.shader.qwen_causal(
                    out,
                    src,
                    weight.contiguous().to("mps"),
                    rows,
                    threads=(10240, rows + 3),
                    group_size=(256, 1),
                )
                return out.cpu()
        return func(*args, **kwargs)
