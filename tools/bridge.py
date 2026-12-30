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
from contextlib import ExitStack, nullcontext
from pathlib import Path

BACKEND_ALIAS = "_magi2_wrapper_backend"
SAMPLE_RATE = 44100
TOKENIZER_FILES = (
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
)
# Exact upstream negative prompt from SandAI MAGI-2 Preview (do not alter spelling).
# typos: off
DEFAULT_NEGATIVE_PROMPT = (
    "Bright tones, overexposed, static, blurred details, subtitles, style, works, paintings, images, static, "
    "overall gray, worst quality, low quality, JPEG compression residue, ugly, incomplete, extra fingers, poorly "
    "drawn hands, poorly drawn faces, deformed, disfigured, misshapen limbs, fused fingers, still picture, messy "
    "background, three legs, many people in the background, walking backwards"
    ", low quality, worst quality, poor quality, noise, background noise, hiss, hum, buzz, crackle, static, "
    "compression artifacts, MP3 artifacts, digital clipping, distortion, muffled, muddy, unclear, echo, reverb, "
    "room echo, over-reverberated, hollow sound, distant, washed out, harsh, shrill, piercing, grating, tinny, "
    "thin sound, boomy, bass-heavy, flat EQ, over-compressed, abrupt cut, jarring transition, sudden silence, "
    "looping artifact, music, instrumental, sirens, alarms, crowd noise, unrelated sound effects, chaotic, "
    "disorganized, messy, cheap sound"
    ", emotionless, flat delivery, deadpan, lifeless, apathetic, robotic, mechanical, monotone, flat intonation, "
    "undynamic, boring, reading from a script, AI voice, synthetic, text-to-speech, TTS, insincere, fake emotion, "
    "exaggerated, overly dramatic, melodramatic, cheesy, cringey, hesitant, unconfident, tired, weak voice, "
    "stuttering, stammering, mumbling, slurred speech, mispronounced, bad articulation, lisp, vocal fry, creaky "
    "voice, mouth clicks, lip smacks, wet mouth sounds, heavy breathing, audible inhales, plosives, p-pops, "
    "coughing, clearing throat, sneezing, speaking too fast, rushed, speaking too slow, dragged out, unnatural "
    "pauses, awkward silence, choppy, disconnected, multiple speakers, two voices, background talking, out of tune, "
    "off-key, autotune artifacts"
)
# typos: on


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


def _encode_sequences_fast(
    text_mod, encoder: Path, sequences, device: str, *, metal=False
):
    """Share one Qwen weight scan across unpadded base and Refiner prompts."""
    import concurrent.futures

    import torch
    from safetensors import safe_open
    from transformers import Qwen3_5TextConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import (
        Qwen3_5TextModel,
        Qwen3_5TextRotaryEmbedding,
        create_causal_mask,
        create_recurrent_attention_mask,
    )

    cfg = Qwen3_5TextConfig.from_pretrained(encoder, local_files_only=True)
    weights = text_mod._reader(encoder, cfg)
    if type(weights) is not text_mod._Weights:
        if metal:
            raise ValueError("--metal-text requires the BF16 text encoder")
        return None

    cfg._attn_implementation = "sdpa"
    n_layers = min(text_mod.FEATURE_LAYER + 1, cfg.num_hidden_layers)
    if n_layers < 1:
        raise ValueError("the text encoder needs at least one layer")

    with torch.inference_mode():
        with torch.device("meta"):
            model = Qwen3_5TextModel(cfg)
        model.layers = model.layers[:n_layers]
        model.norm = torch.nn.Identity()
        rotary_emb = Qwen3_5TextRotaryEmbedding(cfg).to(device=device)
        model.eval().requires_grad_(False)

        hidden_list = []
        pos_embs = []
        text_pos_list = []
        mask_maps = []
        for token_ids, _start in sequences:
            h = weights.embeddings(token_ids, device)
            seq_len = h.shape[1]
            pos_ids = (
                torch.arange(seq_len, device=device).view(1, 1, -1).expand(4, 1, -1)
            )
            t_pos = pos_ids[0]
            pos_emb = rotary_emb(h, pos_ids[1:])
            mask_kwargs = {
                "config": cfg,
                "inputs_embeds": h,
                "attention_mask": torch.ones_like(token_ids, device=device),
                "past_key_values": None,
                "position_ids": t_pos,
            }
            masks = {
                "full_attention": create_causal_mask(**mask_kwargs),
                "linear_attention": create_recurrent_attention_mask(**mask_kwargs),
            }
            hidden_list.append(h)
            pos_embs.append(pos_emb)
            text_pos_list.append(t_pos)
            mask_maps.append(masks)

        layer_keys = [list(layer.state_dict().keys()) for layer in model.layers]
        projected = None
        convolution = nullcontext()
        if metal:
            import qwen_metal

            projected = qwen_metal.install(model.layers)
            convolution = qwen_metal.CausalConv1d()
        lookahead = min(6, n_layers)

        def load_layer(i: int):
            prefix = f"{text_mod.PREFIX}layers.{i}."
            by_file: dict[tuple[Path, str], list[str]] = {}
            for k in layer_keys[i]:
                target = (
                    "mps" if projected is not None and k in projected[i] else device
                )
                by_file.setdefault((weights.file(prefix + k), target), []).append(k)
            state = {}
            for (fp, target), ks in by_file.items():
                # Read large projections directly into their final shared Metal buffers.
                direct = metal and target == "mps"
                with safe_open(
                    fp,
                    framework="pt",
                    device=target if direct else "cpu",
                    backend="pread" if direct else "mmap",
                ) as f:
                    for k in ks:
                        state[k] = f.get_tensor(prefix + k).to(
                            device=target, dtype=torch.bfloat16
                        )
            return state

        futs: list[concurrent.futures.Future | None] = [None] * n_layers
        with concurrent.futures.ThreadPoolExecutor(max_workers=lookahead) as executor:
            for j in range(lookahead):
                futs[j] = executor.submit(load_layer, j)
            for i, layer in enumerate(model.layers):
                fut = futs[i]
                assert fut is not None
                state = fut.result()
                futs[i] = None
                nxt = i + lookahead
                if nxt < n_layers:
                    futs[nxt] = executor.submit(load_layer, nxt)
                layer.load_state_dict(state, strict=True, assign=True)
                ltype = cfg.layer_types[i]
                for s_idx in range(len(hidden_list)):
                    with convolution:
                        hidden_list[s_idx] = layer(
                            hidden_list[s_idx],
                            position_embeddings=pos_embs[s_idx],
                            attention_mask=mask_maps[s_idx][ltype],
                            position_ids=text_pos_list[s_idx],
                            past_key_values=None,
                            use_cache=False,
                        )
                if device == "mps" and i % 4 == 3:
                    torch.mps.synchronize()
                layer.to_empty(device="meta")
            if device == "mps":
                torch.mps.synchronize()

        features = []
        for h, (_token_ids, start) in zip(hidden_list, sequences):
            feat = h[0, start:].to(device="cpu", dtype=torch.bfloat16, copy=True)
            if not torch.isfinite(feat).all():
                raise ValueError("Qwen3.5-27B returned nonfinite MAGI-2 text features")
            features.append(feat)
        return features


def encode_text_fast(text_mod, encoder: Path, prompt: str, device: str, *, metal=False):
    """Stream Qwen3.5-27B layers with 6-thread safetensors lookahead onto MPS or CPU."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(encoder), local_files_only=True)
    token_ids, start = text_mod._tokens(tokenizer, prompt)
    features = _encode_sequences_fast(
        text_mod, encoder, [(token_ids, start)], device, metal=metal
    )
    if features is None:
        return text_mod.encode_text(encoder, prompt, device)
    return features[0]


def preview_tokenizer(tokenizer):
    from tokenizers import Regex, pre_tokenizers

    path = os.environ.get("MAGI2_REF_TEXT")
    if not path:
        raise RuntimeError("use the media flake package to prepare Preview prompts")
    spec = importlib.util.spec_from_file_location("_magi2_preview_text", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("unable to load Preview prompt formatting")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    backend = tokenizer.backend_tokenizer
    isolate = pre_tokenizers.Split(
        Regex(
            r"([\u1100-\u11ff\u2e80-\ua4cf\ua840-\uD7AF\uF900-\uFAFF\uFE30-\uFE4F\uFF65-\uFFDC\U00020000-\U0002FFFF])"
        ),
        "isolated",
    )
    backend.pre_tokenizer = pre_tokenizers.Sequence([isolate, backend.pre_tokenizer])
    return module.json_to_compact_markdown


def normalise_preview(prompt, compact):
    import json

    try:
        parsed = json.loads(prompt)
    except json.JSONDecodeError:
        return prompt
    return compact(prompt) if isinstance(parsed, (dict, list)) else prompt


def encode_refiner_texts(
    text_mod,
    encoder: Path,
    prompt: str,
    include_neg: bool,
    device: str,
    *,
    include_base: bool = False,
    metal: bool = False,
):
    """Encode unwrapped Refiner pos/neg (and optional wrapped base) features in one pass."""
    from transformers import AutoTokenizer, Qwen3_5TextConfig

    tokenizer = AutoTokenizer.from_pretrained(str(encoder), local_files_only=True)
    keys: list[str] = []
    sequences = []
    if include_base:
        keys.append("base")
        sequences.append(text_mod._tokens(tokenizer, prompt))

    # Isolating CJK characters before making the base tokens changes the base model's input.
    compact = preview_tokenizer(tokenizer)

    def raw_tokens(text_str: str):
        ids = tokenizer(
            [normalise_preview(text_str, compact)],
            return_tensors="pt",
            padding="longest",
            max_length=7000,
            truncation=True,
        ).input_ids
        return ids, 0

    keys.append("pos")
    sequences.append(raw_tokens(prompt))
    if include_neg:
        keys.append("neg")
        sequences.append(raw_tokens(DEFAULT_NEGATIVE_PROMPT))

    features = _encode_sequences_fast(text_mod, encoder, sequences, device, metal=metal)
    if features is not None:
        return dict(zip(keys, features))

    # Fallback for quantised/synthetic encoders using upstream _stream.
    cfg = Qwen3_5TextConfig.from_pretrained(encoder, local_files_only=True)
    weights = text_mod._reader(encoder, cfg)
    out = {}
    for key, (ids, start) in zip(keys, sequences):
        out[key] = text_mod._stream(cfg, weights, ids, start, device, lambda: None)
    return out


def _save_outputs(*outputs: tuple[dict, Path]) -> None:
    from safetensors.torch import save_file

    # Stage both encodings before publishing either. Each hard link is atomic
    # and must never replace a file created during the encoding run.
    with ExitStack() as stack:
        ready = []
        for tensors, out in outputs:
            out.parent.mkdir(parents=True, exist_ok=True)
            tmp = stack.enter_context(tempfile.TemporaryDirectory(dir=out.parent))
            staged = Path(tmp) / "output.safetensors"
            clean = {
                name: value.float().cpu().contiguous()
                for name, value in tensors.items()
            }
            save_file(clean, staged)
            ready.append((staged, out))
        for staged, out in ready:
            os.link(staged, out)


def prepare(args: argparse.Namespace) -> None:
    if not 0 <= args.seed < 1 << 64:
        raise ValueError("--seed must be an unsigned 64-bit integer")
    for name in ("width", "height"):
        value = getattr(args, name)
        if value < 32 or value % 16:
            raise ValueError(f"--{name} must be a multiple of 16, at least 32")
    if args.frames < 1 or args.audio_tokens < 1:
        raise ValueError("--frames and --audio-tokens must be positive")

    if args.require_decoder:
        decoder_files(args.models, args.audio_stats)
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
    text_device = "mps" if args.mps_text else "cpu"
    if args.refiner_out is not None:
        encoded = encode_refiner_texts(
            text,
            encoder,
            prompt,
            include_neg=not args.refiner_no_neg,
            device=text_device,
            include_base=True,
            metal=args.metal_text,
        )
        tensors["text"] = encoded["base"]
        ref_tensors = {"pos": encoded["pos"]}
        if "neg" in encoded:
            ref_tensors["neg"] = encoded["neg"]
        _save_outputs((tensors, args.out), (ref_tensors, args.refiner_out))
        return
    if args.mps_text or args.metal_text:
        tensors["text"] = encode_text_fast(
            text, encoder, prompt, text_device, metal=args.metal_text
        )
    else:
        tensors["text"] = text.encode_text(encoder, prompt, text_device)

    _save_outputs((tensors, args.out))


def prepare_refiner(args: argparse.Namespace) -> None:
    encoder = args.models / "text_encoder"
    require_files(args.prompt_file, *(encoder / name for name in TOKENIZER_FILES))
    prompt = args.prompt_file.read_text(encoding="utf-8").strip()
    if not prompt:
        raise ValueError("The prompt file is empty")
    text = backend_module(args.backend, "text")
    text_device = "mps" if args.mps_text else "cpu"
    encoded = encode_refiner_texts(
        text,
        encoder,
        prompt,
        include_neg=not args.no_neg,
        device=text_device,
        include_base=False,
        metal=args.metal_text,
    )
    _save_outputs((encoded, args.out))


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
        os.link(staged, out)


def decoder_files(models: Path, stats: Path | None = None) -> tuple[Path, Path, Path]:
    turbo = models / "turbo_vae"
    if stats is None:
        stats = models / "MAGI-2-INT4-ConvRot" / "audio_latent_stats.safetensors"
    ear = models / "ear_vae.pyt"
    require_files(turbo / "config.json", turbo / "model.safetensors", stats, ear)
    return turbo, stats, ear


def decode(args: argparse.Namespace) -> None:
    import torch
    from safetensors.torch import load_file

    require_files(args.input)
    turbo, stats, ear = decoder_files(args.models, args.audio_stats)

    latents = load_file(args.input)
    for name in ("video", "audio"):
        if name not in latents or latents[name].dtype != torch.float32:
            raise ValueError(f"--input needs a float32 tensor named {name!r}")
        if not torch.isfinite(latents[name]).all():
            raise ValueError(f"--input tensor {name!r} contains non-finite values")

    if args.decimate_refiner and (
        args.fps != 12.5
        or latents["video"].ndim != 4
        or latents["video"].shape[1] % 2 != 1
    ):
        raise ValueError("decimation requires a 2T-1 Refiner grid and 12.5 fps output")
    media = backend_module(args.backend, "media")
    # Audio first: its waveform is small, whereas the decoded frames are not.
    sound = media.decode_audio(ear, stats, latents["audio"], "cpu")
    fps = 25.0 if args.decimate_refiner else args.fps
    if args.metal_decode:
        import turbo_metal

        decoder = backend_module(args.backend, "turbo_vaed")
        frames = turbo_metal.decode(
            media, decoder, turbo, latents["video"], fps, args.tile_size
        )
    else:
        frames = media.decode_video(
            turbo,
            latents["video"],
            fps,
            "mps" if args.mps_decode else "cpu",
            tile_size=args.tile_size,
        )
    if args.decimate_refiner:
        frames = frames[::2]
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
        video = sub.add_mutually_exclusive_group()
        video.add_argument(
            "--metal-decode",
            action="store_true",
            help="decode Turbo-VAED windows on Metal with FP32 convolutions and normalisation",
        )
        video.add_argument(
            "--mps-decode",
            action="store_true",
            help="use PyTorch MPS for video decoding",
        )
        sub.add_argument("--audio-stats", type=Path)
        text = sub.add_mutually_exclusive_group()
        text.add_argument(
            "--metal-text",
            action="store_true",
            help="run the BF16 Qwen projections and causal convolutions on Metal in the pinned CPU reduction order",
        )
        text.add_argument(
            "--mps-text",
            action="store_true",
            help="use PyTorch MPS with parallel layer prefetch for Qwen3.5-27B text encoding",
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
    sub.add_argument(
        "--refiner-out",
        type=Path,
        help="also write unwrapped Refiner pos/neg features in the same Qwen pass",
    )
    sub.add_argument(
        "--refiner-no-neg",
        action="store_true",
        help="skip the negative prompt when writing --refiner-out",
    )

    sub = command("prepare-refiner", prepare_refiner)
    sub.add_argument("--prompt-file", type=Path, required=True)
    sub.add_argument(
        "--no-neg",
        action="store_true",
        help="encode only the positive prompt (for CFG scale 1.0)",
    )

    sub = command("decode", decode)
    sub.add_argument("--decimate-refiner", action="store_true")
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
        if args.mps_decode or args.metal_decode or args.mps_text or args.metal_text:
            import torch

            if not torch.backends.mps.is_available():
                raise RuntimeError(
                    "Metal text and video acceleration require an available PyTorch MPS device"
                )
        outputs = [args.out]
        if getattr(args, "refiner_out", None) is not None:
            outputs.append(args.refiner_out)
        if len({path.resolve() for path in outputs}) != len(outputs):
            raise ValueError("base and Refiner outputs must be distinct")
        for path in outputs:
            if os.path.lexists(path):
                raise FileExistsError(f"{path} already exists")
        args.run(args)
    except (OSError, ValueError, RuntimeError) as error:
        print(f"bridge {args.command}: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
