#!/usr/bin/env python3
"""Offline prompt encoding and media conversion for the Rust MAGI-2 sampler."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.util
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

BACKEND_ALIAS = "_magi2_wrapper_backend"
SAMPLE_RATE = 44100
TOKENIZER_FILES = (
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
)


def backend_module(root: Path, name: str):
    """Import ``<root>/backend/<name>.py`` without importing the ComfyUI extension."""
    package = Path(root).resolve() / "backend"
    loaded = sys.modules.get(BACKEND_ALIAS)
    if loaded is None or Path(loaded.__file__).parent != package:
        init = package / "__init__.py"
        if not init.is_file():
            raise FileNotFoundError(
                f"--backend must be the ComfyUI-MAGI2Wrapper root; {init} is missing"
            )
        for key in [
            k
            for k in sys.modules
            if k == BACKEND_ALIAS or k.startswith(BACKEND_ALIAS + ".")
        ]:
            del sys.modules[key]
        spec = importlib.util.spec_from_file_location(
            BACKEND_ALIAS, init, submodule_search_locations=[str(package)]
        )
        module = importlib.util.module_from_spec(spec)
        sys.modules[BACKEND_ALIAS] = module
        spec.loader.exec_module(module)
    return importlib.import_module(f"{BACKEND_ALIAS}.{name}")


def require_files(*paths: Path) -> None:
    missing = [str(p) for p in paths if not p.is_file()]
    if missing:
        raise FileNotFoundError("Missing model or input files: " + ", ".join(missing))


def noise(shape, seed: int, stream: str):
    import torch

    digest = hashlib.sha256(f"{seed}:{stream}".encode()).digest()
    generator = torch.Generator("cpu").manual_seed(
        int.from_bytes(digest[:8], "little") & ((1 << 63) - 1)
    )
    return torch.randn(
        (1, *shape), generator=generator, device="cpu", dtype=torch.float32
    )[0]


def load_image(path: Path):
    """An EXIF-oriented RGB image as a ComfyUI IMAGE tensor [1, H, W, 3] in [0, 1]."""
    import numpy as np
    import torch
    from PIL import Image, ImageOps

    with Image.open(path) as source:
        rgb = ImageOps.exif_transpose(source).convert("RGB")
    return torch.from_numpy(np.array(rgb, dtype=np.float32) / 255.0)[None]


def prepare(args: argparse.Namespace) -> None:
    from safetensors.torch import save_file

    if not 0 <= args.seed < 1 << 64:
        raise ValueError("--seed must be an unsigned 64-bit integer")
    for name in ("width", "height"):
        value = getattr(args, name)
        if value < 32 or value % 16:
            raise ValueError(f"--{name} must be a multiple of 16, at least 32")
    if args.frames < 1 or args.audio_tokens < 1:
        raise ValueError("--frames and --audio-tokens must be positive")

    if args.require_decoder:
        decoder_files(args.models)
        ffmpeg_executable()
    encoder = args.models / "text_encoder"
    require_files(args.prompt_file, *(encoder / name for name in TOKENIZER_FILES))
    # The official CLI strips the prompt file, and the tokens depend on it.
    prompt = args.prompt_file.read_text(encoding="utf-8").strip()
    if not prompt:
        raise ValueError("The prompt file is empty")
    vae = args.models / "Wan2.2_VAE.pth"
    image = None
    if args.image is not None:
        require_files(args.image, vae)
        image = load_image(args.image)

    grid = (args.frames, args.height // 16, args.width // 16)
    tensors = {
        "video": noise((48, *grid), args.seed, "base_video"),
        "audio": noise((args.audio_tokens, 64), args.seed, "base_audio"),
    }
    if image is not None:
        media = backend_module(args.backend, "media")
        tensors["first_frame"] = media.encode_frame(
            vae, image, args.width, args.height, "cpu"
        )
    text = backend_module(args.backend, "text")
    tensors["text"] = text.encode_text(encoder, prompt, "cpu")

    tensors = {
        name: value.float().cpu().contiguous() for name, value in tensors.items()
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as tmp:
        staged = Path(tmp) / "conditions.safetensors"
        save_file(tensors, staged)
        os.replace(staged, args.out)


def ffmpeg_executable() -> str:
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except (ImportError, RuntimeError):
        found = shutil.which("ffmpeg")
        if found is None:
            raise RuntimeError("Install imageio-ffmpeg or put ffmpeg on PATH") from None
        return found


def mux(out: Path, frames, waveform, fps: float) -> None:
    """Write [T, H, W, 3] frames in [0, 1] and a [2, S] waveform as H.264 and AAC."""
    _, height, width, _ = frames.shape
    samples = round(len(frames) * SAMPLE_RATE / fps)
    if waveform.shape[-1] < samples:
        raise ValueError(
            f"Audio is shorter than the video: {waveform.shape[-1]} samples, need {samples}"
        )
    ffmpeg = ffmpeg_executable()
    out.parent.mkdir(parents=True, exist_ok=True)
    # Staged beside the output, so an interrupted run never leaves a partial MP4 there.
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        audio = Path(tmp) / "audio.f32"
        waveform[:, :samples].clamp(-1, 1).T.contiguous().numpy().astype("<f4").tofile(
            audio
        )
        staged = Path(tmp) / "video.mp4"
        command = [
            ffmpeg, "-y", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", str(fps), "-i", "pipe:0",
            "-f", "f32le", "-ar", str(SAMPLE_RATE), "-ac", "2", "-i", str(audio),
            "-c:v", "libx264", "-crf", "17", "-preset", "medium", "-pix_fmt", "yuv420p", "-bf", "0",
            "-c:a", "aac", "-shortest", str(staged),
        ]  # fmt: skip
        with tempfile.TemporaryFile() as errors:
            process = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=errors)
            try:
                try:
                    for frame in frames:
                        process.stdin.write(frame.mul(255).byte().numpy().tobytes())
                    process.stdin.close()
                except BrokenPipeError:
                    pass  # The exit status and stderr below carry the reason.
                if process.wait() != 0:
                    errors.seek(0)
                    raise RuntimeError(
                        "ffmpeg failed: "
                        + errors.read().decode(errors="replace").strip()
                    )
            finally:
                if process.poll() is None:
                    process.kill()
                    process.wait()
        os.replace(staged, out)


def decoder_files(models: Path) -> tuple[Path, Path, Path]:
    turbo = models / "turbo_vae"
    stats = models / "MAGI-2-INT4-ConvRot" / "audio_latent_stats.safetensors"
    ear = models / "ear_vae.pyt"
    require_files(turbo / "config.json", turbo / "model.safetensors", stats, ear)
    return turbo, stats, ear


def decode(args: argparse.Namespace) -> None:
    import torch
    from safetensors.torch import load_file

    require_files(args.input)
    turbo, stats, ear = decoder_files(args.models)

    latents = load_file(args.input)
    for name in ("video", "audio"):
        if name not in latents or latents[name].dtype != torch.float32:
            raise ValueError(f"--input needs a float32 tensor named {name!r}")
        if not torch.isfinite(latents[name]).all():
            raise ValueError(f"--input tensor {name!r} contains non-finite values")

    media = backend_module(args.backend, "media")
    # Audio first: its waveform is small, whereas the decoded frames are not.
    sound = media.decode_audio(ear, stats, latents["audio"], "cpu")
    frames = media.decode_video(
        turbo,
        latents["video"],
        args.fps,
        "mps" if args.mps_decode else "cpu",
        tile_size=args.tile_size,
    )
    mux(args.out, frames, sound["waveform"][0], args.fps)


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = root.add_subparsers(dest="command", required=True)

    def command(name, run):
        sub = commands.add_parser(name)
        sub.set_defaults(run=run)
        sub.add_argument(
            "--backend", type=Path, required=True, help="ComfyUI-MAGI2Wrapper root"
        )
        sub.add_argument(
            "--models", type=Path, required=True, help="model root directory"
        )
        sub.add_argument("--out", type=Path, required=True)
        sub.add_argument(
            "--mps-decode",
            action="store_true",
            help="use PyTorch MPS for video decoding",
        )
        return sub

    sub = command("prepare", prepare)
    sub.add_argument("--prompt-file", type=Path, required=True)
    sub.add_argument("--seed", type=int, required=True)
    sub.add_argument("--width", type=int, required=True, help="pixels")
    sub.add_argument("--height", type=int, required=True, help="pixels")
    sub.add_argument("--frames", type=int, required=True, help="latent video frames")
    sub.add_argument("--audio-tokens", type=int, required=True)
    sub.add_argument("--image", type=Path, help="first frame")
    sub.add_argument(
        "--require-decoder",
        action="store_true",
        help="check output codecs before encoding",
    )

    sub = command("decode", decode)
    sub.add_argument("--fps", type=float, choices=(12.5, 25.0), required=True)
    sub.add_argument("--input", type=Path, required=True)
    sub.add_argument(
        "--tile-size",
        type=int,
        default=512,
        help="output pixels; 0 decodes full frames",
    )
    return root


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    # Set before any Hugging Face import: they read these once.
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    # The backend checkout may be read-only reference code.
    sys.dont_write_bytecode = True
    try:
        if args.mps_decode:
            import torch

            if not torch.backends.mps.is_available():
                raise RuntimeError(
                    "--mps-decode requires an available PyTorch MPS device"
                )
        args.run(args)
    except (OSError, ValueError, RuntimeError) as error:
        print(f"bridge {args.command}: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
