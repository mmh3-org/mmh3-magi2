"""Run the packaged CLI offline with synthetic encoders, transformer and decoders."""

import json
import math
import os
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast, Qwen3_5TextConfig, Qwen3_5TextModel

from bridge import backend_module, ffmpeg_executable
from reference import ROOT, make_checkpoint, stream


def sparse_file(tensors, path):
    dtypes = {
        torch.float32: "F32",
        torch.int8: "I8",
        torch.uint8: "U8",
        torch.bfloat16: "BF16",
    }
    offset, header = 0, {}
    for key, value in tensors.items():
        end = offset + value.numel() * value.element_size()
        header[key] = dict(
            dtype=dtypes[value.dtype],
            shape=list(value.shape),
            data_offsets=[offset, end],
        )
        offset = end
    data = json.dumps(header).encode()
    data += b" " * (-len(data) % 8)

    with path.open("xb") as file:
        file.write(struct.pack("<Q", len(data)) + data)
        base = file.tell()
        file.truncate(base + offset)
        for key, value in tensors.items():
            pos = base + header[key]["data_offsets"][0]
            if key.endswith(".comfy_quant"):
                file.seek(pos)
                file.write(bytes(value.tolist()))
            elif key.endswith("router.expert_bias"):
                # Route to the same eight experts without relying on tie-breaking.
                file.seek(pos)
                file.write((struct.pack("<f", 1.0) * 8 + bytes(4 * 248)) * 16)
            elif key.startswith("pre_adapter.") and key.endswith(".bias"):
                file.seek(pos)
                file.write(struct.pack("<f", 1.0) * value.shape[0])
            elif key.startswith("post_adapter."):
                rows, width = value.shape
                for i in range(rows):
                    file.seek(pos + 4 * (i * width + 64 + i))
                    file.write(struct.pack("<f", 1.0 if "video" in key else -1.0))


def text_encoder(root):
    folder = root / "text_encoder"
    folder.mkdir()
    vocab = {
        "[UNK]": 0,
        "<|im_end|>": 1,
        "User": 2,
        "Prompt:": 3,
        "rain": 4,
        "<|im_start|>": 5,
    }
    tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    fast = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        unk_token="[UNK]",
        eos_token="<|im_end|>",
        bos_token="<|im_start|>",
    )
    fast.chat_template = "{{ '<|im_start|> User Prompt: rain <|im_end|>' }}"
    fast.save_pretrained(folder)
    config = Qwen3_5TextConfig(
        num_hidden_layers=64,
        hidden_size=5120,
        vocab_size=8,
        intermediate_size=32,
        head_dim=128,
        num_attention_heads=1,
        num_key_value_heads=1,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_num_key_heads=1,
        linear_num_value_heads=1,
        layer_types=["linear_attention"] * 3 + ["full_attention"] * 61,
    )
    config.save_pretrained(folder)
    with torch.device("meta"):
        network = Qwen3_5TextModel(config)
    sparse_file(
        {
            "model.language_model." + key: v.bfloat16()
            for key, v in network.state_dict().items()
        },
        folder / "model.safetensors",
    )


def codecs(root, model):
    folder = root / "turbo_vae"
    folder.mkdir()
    config = dict(
        decoder_block_out_channels=[8, 8, 8],
        decoder_layers_per_block=[1] * 4,
        decoder_spatio_temporal_scaling=[True] * 3,
        decoder_spatio_only=[True, False, False],
        latent_channels=48,
        patch_size=2,
        use_unpatchify=True,
        temporal_compression_ratio=4,
        spatial_compression_ratio=16,
        decoder_causal=False,
        decoder_is_dw_conv=[False] * 3,
        first_chunk_size=3,
        step_size=2,
        resnet_norm_eps=1e-6,
    )
    (folder / "config.json").write_text(json.dumps(config))
    video = backend_module(ROOT, "turbo_vaed").TurboDecoder(config)
    save_file(dict(video.state_dict()), folder / "model.safetensors")
    with torch.device("meta"):
        audio = backend_module(ROOT, "ear_vae").AudioDecoder()
        frame = backend_module(ROOT, "vae2_2").FrameEncoder()
    for network, filename in [(audio, "ear_vae.pyt"), (frame, "Wan2.2_VAE.pth")]:
        state = {}
        for key, value in network.state_dict().items():
            # Expanded views share scalar storage and keep the checkpoint small.
            scalar = 0.001 if ("weight" in key or "gamma" in key) else 0.0
            state[key] = torch.tensor(scalar, dtype=value.dtype).expand(value.shape)
        torch.save(state, root / filename)
    save_file(
        {"std": torch.ones(64), "mean": torch.zeros(64)},
        model / "audio_latent_stats.safetensors",
    )


def check_latents(root, exe, model, arch):
    source, target = root / "inputs.safetensors", root / "outputs.safetensors"
    first = torch.full((48, 1, 2, 2), 0.75)
    save_file(
        dict(
            first_frame=first,
            video=torch.full((48, 2, 2, 2), 0.5),
            audio=torch.full((18, 64), -0.125),
            text=torch.full((4, 5120), 0.25),
        ),
        source,
    )
    cmd = [
        exe, "sample", "--model", model, "--input", source, "--out", target,
        "--width", "32", "--height", "32", "--seconds", "0.4", "--steps", "1",
    ]  # fmt: skip
    subprocess.run(cmd, check=True)
    # Zero branch weights leave uniform mixing of four streams. Only the first
    # stream carries the 64 time channels, so their average determines the RMS.
    angles = 1000 * 10000 ** (-torch.arange(32).float() / 32)
    clock = torch.cat([angles.cos(), angles.sin()]).bfloat16().float()
    mean = ((clock + 3) / 4).bfloat16().float()
    rms = math.sqrt(1 + (mean.square().sum().item() - 64) / arch.hidden_size + 1e-6)
    outputs = load_file(target)
    torch.testing.assert_close(outputs["video"][:, :1], first, rtol=0, atol=0)
    for part, expected in [
        (outputs["video"][:, 1:], 0.5 - 1 / rms),
        (outputs["audio"], -0.125 + 1 / rms),
    ]:
        torch.testing.assert_close(
            part, torch.full_like(part, expected), rtol=0, atol=1e-4
        )


def generate(root, exe, image, fps, frames):
    name = "image" if image else "text"
    out = root / (name + ".mp4")
    cmd = [
        exe, "generate", "--models", root, "--prompt-file", root / "prompt.txt",
        "--width", "32", "--height", "32", "--fps", fps, "--seconds", "0.4",
        "--steps", "1", "--out", out,
    ]  # fmt: skip
    if image:
        cmd.extend(["--image", root / "first.ppm", "--tile-size", "128"])
    subprocess.run(cmd, check=True)
    ffmpeg = [ffmpeg_executable(), "-loglevel", "error", "-i", out]
    video = subprocess.check_output(
        [*ffmpeg, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    )
    stereo = subprocess.check_output([*ffmpeg, "-f", "f32le", "-"])
    if len(video) != frames * 32 * 32 * 3 or len(stereo) != 17640 * 2 * 4:
        raise ValueError(f"Unexpected frame or audio count for {name}")
    if not all(math.isfinite(x) for (x,) in struct.iter_unpack("<f", stereo)):
        raise ValueError(f"Non-finite audio for {name}")
    print(
        f"{name} input produced {frames} frames and 17,640 stereo samples",
        file=sys.stderr,
    )


def run_pipeline(root, exe):
    with tempfile.TemporaryFile(dir=root) as probe:
        probe.truncate(4 * 1024 * 1024)
        if os.fstat(probe.fileno()).st_blocks:
            raise RuntimeError(
                "This check requires sparse files. Set TMPDIR to an APFS volume."
            )
    model = root / "MAGI-2-INT4-ConvRot"
    model.mkdir()
    torch.manual_seed(19)
    arch = stream.config().arch_config
    with torch.device("meta"):
        make_checkpoint(model, arch, sparse_file)
    check_latents(root, exe, model, arch)
    text_encoder(root)
    codecs(root, model)
    (root / "prompt.txt").write_text("rain")
    (root / "first.ppm").write_bytes(b"P6\n32 32\n255\n" + bytes([24, 80, 160]) * 1024)
    generate(root, exe, True, "12.5", 5)
    generate(root, exe, False, "25", 10)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        run_pipeline(Path(tmp), sys.argv[1])
