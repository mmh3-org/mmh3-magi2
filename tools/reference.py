"""Make a small, deterministic ConvRot checkpoint and run the pinned PyTorch sampler."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import torch
from safetensors.torch import save_file

from bridge import backend_module, noise

ROOT = Path(os.environ["MAGI2_BACKEND"])
model = backend_module(ROOT, "magi2")
proxy = backend_module(ROOT, "data_proxy")
stream = backend_module(ROOT, "stream")
config = backend_module(ROOT, "magi2_config")
weights = backend_module(ROOT, "weights")


def architecture():
    return config.ModelConfig(
        num_layers=3,
        hidden_size=256,
        head_dim=128,
        num_heads_q=4,
        num_heads_kv=2,
        text_in_channels=32,
        intermediate_size=512,
        mm_layers=[0, 2],
        moe_config=config.MoEConfig(
            num_experts=8,
            top_k=2,
            num_heads=2,
            moe_layers=[1],
            expert_intermediate_size=512,
            shared_expert_intermediate_size=512,
            modality_specific_expert_intermediate_size=512,
            split_merge_intermediate_size=512,
        ),
    )


def codebook_auxiliary(shape, index):
    levels = torch.tensor(
        [
            0.0,
            0.5,
            -0.75,
            1.25,
            -1.5,
            2.0,
            -2.5,
            3.25,
            -4.0,
            5.5,
            -6.75,
            8.0,
            -10.25,
            12.5,
            -14.75,
            32.0,
        ],
        dtype=torch.float32,
    ).roll(index)
    relative_levels = torch.tensor(
        [
            0.0625,
            0.09375,
            0.125,
            0.1875,
            0.25,
            0.375,
            0.5,
            0.625,
            0.75,
            1.0,
            1.5,
            2.0,
            3.0,
            4.0,
            8.0,
            12.0,
        ],
        dtype=torch.float32,
    )
    relative_shape = (*shape[:-1], shape[-1] // 16)
    relative_index = torch.arange(torch.Size(relative_shape).numel())
    relative = relative_levels[
        (relative_index * 5 + relative_index // relative_shape[-1] * 3 + index * 7)
        % relative_levels.numel()
    ].reshape(relative_shape)
    channel_shape = shape[:-1]
    channel_index = torch.arange(torch.Size(channel_shape).numel())
    channel = 0.0002 + 0.0006 * ((channel_index * 7 + index * 3) % 17).float() / 16
    return (
        levels.contiguous(),
        channel.reshape(channel_shape).contiguous(),
        relative.to(torch.float8_e4m3fn).contiguous(),
    )


def parameters(module, prefix, codebook=False):
    tensors = {}
    matrix_index = 0
    for name, param in module.state_dict().items():
        key = prefix + name
        if param.dtype == torch.float32:
            if "norm.weight" in name:
                value = 1 + 0.1 * torch.randn(param.shape)
            elif param.ndim == 1:
                value = 0.04 * torch.randn(param.shape)
            else:
                value = torch.randn(param.shape) * (0.5 / param.shape[-1] ** 0.5)
            tensors[key] = value
            continue
        assert param.dtype == torch.bfloat16
        key = key.removesuffix(".weight")
        if codebook:
            meta = dict(
                format="asym_w4a8_int8",
                group_size=16,
                convrot=True,
                convrot_groupsize=256,
            )
        else:
            meta = dict(
                format="convrot_w4a4",
                convrot=True,
                convrot_groupsize=256,
                quant_group_size=64,
            )
        if param.ndim == 3:
            meta["num_experts"] = param.shape[0]
        tensors[key + ".comfy_quant"] = torch.tensor(
            list(json.dumps(meta).encode()), dtype=torch.uint8, device="cpu"
        )
        shape = (*param.shape[:-1], param.shape[-1] // 2)
        tensors[key + ".weight"] = torch.randint(-128, 128, shape, dtype=torch.int8)
        if codebook:
            levels, channel, relative = codebook_auxiliary(param.shape, matrix_index)
            matrix_index += 1
            tensors[key + ".weight_codebook"] = levels
            tensors[key + ".weight_s_channel"] = channel
            tensors[key + ".weight_s_rel"] = relative
            continue
        tensors[key + ".weight_scale"] = (0.5 + torch.rand(param.shape[:-1])) / 256
    return tensors


def make_checkpoint(root, arch, write_shard=save_file, *, codebook=False):
    with torch.device("meta"):
        net = model.Magi2Transformer(arch)
    tensors = parameters(
        net.pre_adapter, "pre_adapter.", codebook=codebook
    ) | parameters(net.post_adapter, "post_adapter.", codebook=codebook)
    index = {}
    for i in range(-1, arch.num_layers):
        if i >= 0:
            tensors = parameters(
                net.block.layers[i], f"block.layers.{i}.", codebook=codebook
            )
        name = f"part-{i + 1}.safetensors"
        write_shard(tensors, root / name)
        index.update(dict.fromkeys(tensors, name))
    (root / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": index})
    )


def sample(root, net, conditioned):
    name = "image" if conditioned else "text"
    grid = (2, 4, 4)
    audio_len = 18
    video = noise((48, *grid), 42, "base_video")
    audio = noise((audio_len, 64), 42, "base_audio")
    text = torch.randn(7, 32)
    tensors = dict(video=video, audio=audio, text=text)
    if conditioned:
        first = torch.randn(48, 1, 4, 4)
        tensors["first_frame"] = first
    save_file(tensors, root / f"{name}-input.safetensors")
    seq = proxy.Sequence(
        stream.config().evaluation_config.data_proxy_config,
        grid=grid,
        fps=12.5,
        stride=4,
        audio_len=audio_len,
        text=text,
        refs=proxy.References(),
        device="cpu",
    )
    for steps, exponent, suffix in [(2, 1.0, ""), (10, 1.25, "-fast")]:
        video = tensors["video"].clone()
        audio = tensors["audio"].clone()
        clock = torch.linspace(1, 0, steps + 1, dtype=torch.float64).pow(exponent)
        vt, at = (s * clock / (1 + (s - 1) * clock) for s in (7, 3))
        previous = None
        for i in range(steps):
            times = vt[i].float().repeat(grid[0])
            if conditioned:
                times[0] = 0
                video[:, :1].copy_(first)
            v, a = seq.forward(net, video, times, audio, float(at[i].float()))
            video.sub_(v * (vt[i] - vt[i + 1]))
            dt = at[i] - at[i + 1]
            if previous is not None and i + 1 < steps:
                ratio = min(1.2, float(dt / (at[i - 1] - at[i])))
                audio.sub_((a + 0.5 * ratio * (a - previous)) * dt)
            else:
                audio.sub_(a * dt)
            previous = a
            if conditioned:
                video[:, :1].copy_(first)
        save_file(
            dict(video=video, audio=audio),
            root / f"{name}{suffix}-reference.safetensors",
        )


def expert(root):
    from safetensors import safe_open

    prefix = "block.layers.2.mlp.moe_mlp."
    tensors = {}
    with safe_open(os.environ["MAGI2_EXPERT_SHARD"], framework="pt") as reader:
        codebook = prefix + "W_gate_up.weight_codebook" in reader.keys()
        fmt = "asym_w4a8_int8" if codebook else "convrot_w4a4"
        parts = (
            ["weight", "weight_s_rel", "weight_s_channel", "weight_codebook"]
            if codebook
            else ["weight", "weight_scale"]
        )
        for name in ["W_gate_up", "W_down"]:
            for part in parts:
                key = f"{name}.{part}"
                if part == "weight_codebook":
                    tensors[key] = reader.get_tensor(prefix + key)
                else:
                    tensors[key] = reader.get_slice(prefix + key)[:1].contiguous()

    def project(x, name):
        data = [tensors[f"{name}.{part}"] for part in parts]
        matrix = weights.unpack(fmt, data)[0]
        if codebook:
            tensors[name + ".expanded"] = matrix.float()
        return weights.rotate(x) @ matrix.T

    x = torch.randn(17, 512).bfloat16()
    hidden = model.swiglu7(project(x, "W_gate_up")).bfloat16()
    tensors["input"] = x.float()
    tensors["expected"] = project(hidden, "W_down").float()
    save_file(tensors, root / "expert.safetensors")


@torch.inference_mode()
def main(root, codebook=False):
    torch.set_num_threads(2)
    torch.manual_seed(104729)
    arch = architecture()
    make_checkpoint(root, arch, codebook=codebook)
    swap = weights.Swap(experts_per_batch=3, prefetch=False, fast_grouped_mm=False)
    net = stream.StreamingTransformer(
        root, swap, "cpu", lambda: None, lambda: None, cfg=arch
    )
    try:
        sample(root, net, False)
        sample(root, net, True)
    finally:
        net.close()
    if os.environ.get("MAGI2_EXPERT_SHARD"):
        expert(root)


if __name__ == "__main__":
    main(Path(sys.argv[1]), "--codebook" in sys.argv[2:])
