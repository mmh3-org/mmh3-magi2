"""FP32 Metal kernels for the MAGI-2 Turbo-VAED decoder on Apple silicon."""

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
        # The 12-channel colour head does not fill a 64-channel matrix tile.
        self.matrix = op.kernel_size == (3, 3, 3) and n % 64 == 0
        signature = (self.dims, self.depth, self.side, self.tile, upsample, self.matrix)
        if signature not in shaders:
            header = (
                f"#define UPSAMPLE {int(upsample)}\n"
                f"#define DIMS {self.dims}\n#define DEPTH {self.depth}\n"
                f"#define SPATIAL {self.side}\n#define TILE {self.tile}\n"
            )
            if self.matrix:
                source = (
                    Path(__file__)
                    .with_name("turbo3d.metal")
                    .read_text(encoding="utf-8")
                )
            shaders[signature] = torch.mps.compile_shader(header + source)
        self.kernel = shaders[signature].turbo_conv
        weight = op.weight.reshape(n, -1)
        if not self.matrix:
            weight = weight.t()
        self.register_buffer("weight", weight.contiguous().to("mps"))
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
            or x.device.type not in ("cpu", "mps")
            or self.weight.device.type != "mps"
            or self.bias.device.type != "mps"
            or self.weight.dtype != torch.float32
            or self.bias.dtype != torch.float32
            or (ci * self.side**2 * self.depth, co)
            != (self.weight.shape[::-1] if self.matrix else self.weight.shape)
            or min(x.shape) < 1
            or max(ci, co) * t * h * w >= 2**32
        ):
            raise ValueError("unsupported Turbo-VAED tile")
        if w != width:
            x = torch.nn.functional.pad(x, (0, (w - width) // factor))
        shape = (1, co, t, h, w) if self.dims == 3 else (t, co, h, w)
        out = torch.empty(shape, dtype=torch.float32, device="mps")
        if self.matrix:
            threads = (32 * ((w + 15) // 16), h * t, co // 64)
            group = (32, 1, 1)
        else:
            threads = (w // 4, h * t, co // self.tile)
            group = (min(w // 4, 8), 1, min(co // self.tile, 4))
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
            threads=threads,
            group_size=group,
        )
        return out[..., :width].contiguous().to(x.device)


def scalar_tail_indices(length, threads):
    # ATen's native pool uses at least 32768 elements per task. The arm64
    # scalar loop uses expf for SiLU and preserves negative zero for ReLU.
    chunk = max(32768, (length + threads - 1) // threads)
    indices = []
    for start in range(0, length, chunk):
        end = min(start + chunk, length)
        indices.extend(range(end - (end - start) % 8, end))
    return indices


class Normalise:
    NONE, RELU, SILU = range(3)

    def __init__(self, backend):
        self.fallback = backend._norm
        self.shader = torch.mps.compile_shader(
            Path(__file__).with_name("turbo_norm.metal").read_text(encoding="utf-8")
        )
        self.tails = {}

    def scalar_indices(self, length):
        key = (length, torch.get_num_threads())
        if key not in self.tails:
            ids = scalar_tail_indices(*key)
            self.tails[key] = (
                torch.tensor(ids, dtype=torch.long, device="mps") if ids else None
            )
        return self.tails[key]

    def __call__(self, x, activation, eps=1e-8):
        if activation not in (self.NONE, self.RELU, self.SILU):
            raise ValueError("unexpected Turbo-VAED activation")
        if (
            x.ndim != 5
            or x.shape[0] != 1
            or x.dtype != torch.float32
            or min(x.shape) < 1
        ):
            raise ValueError("expected one FP32 Turbo-VAED window")
        _, channels, _, height, width = x.shape
        # ATen sums the last incomplete block of 32 positions in a different order.
        if (
            channels not in (64, 128, 256, 512)
            or height * width % 32
            or x.numel() >= 2**32
        ):
            y = self.fallback(x.cpu(), eps)
            if activation == self.RELU:
                y.relu_()
            elif activation == self.SILU:
                torch.nn.functional.silu(y, inplace=True)
            return y.to("mps")

        plane = x.numel() // channels
        source = x.contiguous().to("mps")
        dest = torch.empty_like(source)
        indices = self.scalar_indices(x.numel()) if activation != self.NONE else None
        self.shader.turbo_rms(
            source,
            channels,
            plane,
            eps,
            dest,
            activation if indices is None else self.NONE,
            threads=(plane,),
            group_size=(min(plane, 256),),
        )
        if indices is not None:
            flat = dest.flatten()
            tails = flat.index_select(0, indices).cpu()
            self.shader.turbo_activate(
                flat, activation, threads=(flat.numel(),), group_size=(256,)
            )
            # Keep these calls shorter than the vector loop, even across task boundaries.
            for part in tails.split(7):
                if activation == self.RELU:
                    part.relu_()
                else:
                    torch.nn.functional.silu(part, inplace=True)
            flat.index_copy_(0, indices, tails.to("mps"))
        return dest


class Residual(nn.Module):
    def __init__(self, block, norm):
        super().__init__()
        self.block = block
        self.norm = norm
        if not isinstance(block.activation, (nn.ReLU, nn.SiLU)):
            raise ValueError("unexpected Turbo-VAED activation")
        self.activation = (
            norm.RELU if isinstance(block.activation, nn.ReLU) else norm.SILU
        )

    def forward(self, x):
        h = self.block.conv1(self.norm(x, self.activation))
        h = self.block.conv2(self.norm(h, self.norm.SILU))
        if self.block.conv_shortcut is not None:
            x = self.block.conv_shortcut(self.norm(x, self.norm.NONE, self.block.eps))
        return h.add_(x)


class Decoder(nn.Module):
    def __init__(self, model, backend):
        super().__init__()
        self.model = model
        self.first = model.first
        self.step = model.step
        self.norm = Normalise(backend)
        install(model, backend)
        for key, block in list(model.named_modules()):
            if isinstance(block, backend._Residual):
                model.set_submodule(key, Residual(block, self.norm))

    def windows(self, latent):
        # Use the pinned decoder's padding and overlap logic with our forward pass.
        yield from type(self.model).windows(self, latent)

    def forward(self, z, first):
        x = self.model.mid_block(self.model.conv_in(z.to("mps")), first)
        for block in self.model.up_blocks:
            x = block(x, first)
        y = self.model.conv_out(self.norm(x, self.norm.SILU)).cpu()
        b, _, t, h, w = y.shape
        return (
            y.view(b, 3, 2, 2, t, h, w)
            .permute(0, 1, 4, 5, 3, 6, 2)
            .reshape(b, 3, t, h * 2, w * 2)
        )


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
    model = Decoder(backend.load_decoder(path, device, torch.float32), backend)
    full_size = max(video.shape[-2:]) * 16
    size = min(tile_size or full_size, full_size)
    rows = list(media._tiles(video.shape[-2] * 16, size))
    columns = list(media._tiles(video.shape[-1] * 16, size))
    return media._render(
        model, video, fps, device, torch.float32, rows, columns, None, None
    )
