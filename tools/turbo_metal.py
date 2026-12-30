"""FP32 convolutions for the MAGI-2 Turbo-VAED decoder on Apple silicon."""

from pathlib import Path

import torch
from torch import nn


class Convolution(nn.Module):
    def __init__(self, op, shaders, source, upsample=False):
        super().__init__()
        if not isinstance(op, (nn.Conv3d, nn.Conv2d)):
            raise ValueError("expected a Turbo-VAED convolution")
        self.dims = 3 if isinstance(op, nn.Conv3d) else 2
        self.depth = op.kernel_size[0] if self.dims == 3 else 1
        self.side = op.kernel_size[-1]
        padding = self.side // 2
        n = op.out_channels
        if (
            op.in_channels not in (48, 64, 128, 256, 512)
            or n not in (12, 64, 128, 256, 512, 1024)
            or op.kernel_size not in ((3, 3, 3), (3, 3), (3, 1, 1), (1, 1, 1))
            or op.bias is None
            or op.weight.dtype != torch.float32
            or op.bias.dtype != torch.float32
            or op.weight.shape != (n, op.in_channels) + op.kernel_size
            or op.bias.shape != (n,)
            or op.groups != 1
            or op.dilation != (1,) * self.dims
            or op.stride != (1,) * self.dims
            or op.padding != ((0, padding, padding) if self.dims == 3 else (1, 1))
            or op.padding_mode != "zeros"
        ):
            raise ValueError("unexpected Turbo-VAED convolution")
        if upsample and self.dims != 2:
            raise ValueError("expected spatial Turbo-VAED upsampling")
        self.upsample = upsample
        self.tile = 4 if n == 12 else 8
        signature = (self.dims, self.depth, self.side, self.tile, upsample)
        if signature not in shaders:
            header = (
                f"#define UPSAMPLE {int(upsample)}\n"
                f"#define DIMS {self.dims}\n#define DEPTH {self.depth}\n"
                f"#define SPATIAL {self.side}\n#define TILE {self.tile}\n"
            )
            shaders[signature] = torch.mps.compile_shader(header + source)
        self.kernel = shaders[signature].turbo_conv
        self.register_buffer(
            "weight", op.weight.reshape(n, -1).t().contiguous().to("mps")
        )
        self.register_buffer("bias", op.bias.contiguous().to("mps"))

    def forward(self, x):
        if self.dims == 3 and x.ndim == 5 and x.shape[0] == 1:
            _, ci, t, h, width = x.shape
        elif self.dims == 2 and x.ndim == 4:
            t, ci, h, width = x.shape
        else:
            raise ValueError("expected one video tile or a batch of frames")
        factor = 2 if self.upsample else 1
        width *= factor
        h *= factor
        w = (width + 3) // 4 * 4
        co = self.bias.numel()
        if (
            x.dtype != torch.float32
            or x.device.type != "cpu"
            or self.weight.device.type != "mps"
            or self.bias.device.type != "mps"
            or self.weight.dtype != torch.float32
            or self.bias.dtype != torch.float32
            or (ci * self.side**2 * self.depth, co) != self.weight.shape
            or min(x.shape) < 1
            or max(ci, co) * t * h * w >= 2**32
        ):
            raise ValueError("unsupported Turbo-VAED tile")
        if w != width:
            x = torch.nn.functional.pad(x, (0, (w - width) // factor))
        shape = (1, co, t, h, w) if self.dims == 3 else (t, co, h, w)
        out = torch.empty(shape, dtype=torch.float32, device="mps")
        self.kernel(
            out,
            x.contiguous().to("mps"),
            self.weight,
            self.bias,
            ci,
            co,
            t,
            h,
            w,
            threads=(w // 4, h * t, co // self.tile),
            group_size=(min(w // 4, 8), 1, min(co // self.tile, 4)),
        )
        return out.cpu()[..., :width].contiguous()


def install(model, backend):
    source = Path(__file__).with_name("turbo.metal").read_text(encoding="utf-8")
    shaders = {}
    upsample = set()
    for block in model.modules():
        if isinstance(block, backend._Upsample):
            resize, conv = block.resample
            if not (
                isinstance(resize, nn.Upsample)
                and resize.mode == "nearest-exact"
                and resize.scale_factor == 2
                and isinstance(conv, nn.Conv2d)
                and conv.kernel_size == (3, 3)
            ):
                raise ValueError("unexpected Turbo-VAED spatial upsampler")
            upsample.add(conv)
            block.resample[0] = nn.Identity()
    for key, layer in list(model.named_modules()):
        if isinstance(layer, backend._Conv):
            op = layer.conv
        elif isinstance(layer, nn.Conv2d) and layer.kernel_size == (3, 3):
            op = layer
        else:
            continue
        model.set_submodule(key, Convolution(op, shaders, source, op in upsample))


@torch.inference_mode()
def decode(media, backend, path, video, fps, tile_size):
    if video.ndim != 4 or video.shape[0] != 48 or min(video.shape) < 1:
        raise ValueError("expected MAGI-2 latents [48, T, H, W]")
    if fps not in (12.5, 25) or tile_size < 0 or tile_size % 16 or tile_size == 16:
        raise ValueError("invalid frame rate or tile size")
    device = torch.device("cpu")
    model = backend.load_decoder(path, device, torch.float32)
    install(model, backend)
    full_size = max(video.shape[-2:]) * 16
    size = min(tile_size or full_size, full_size)
    rows = list(media._tiles(video.shape[-2] * 16, size))
    columns = list(media._tiles(video.shape[-1] * 16, size))
    return media._render(
        model, video, fps, device, torch.float32, rows, columns, None, None
    )
