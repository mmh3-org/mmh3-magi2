"""CPU checks for bridge.py. Set MAGI2_BACKEND to a ComfyUI-MAGI2Wrapper checkout.

Model networks are replaced by tiny deterministic fixtures; the backend's
pre/post-processing, torch, safetensors and ffmpeg are real. No downloads.
"""

import hashlib
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

sys.dont_write_bytecode = True

import bridge  # noqa: E402

BACKEND = os.environ.get("MAGI2_BACKEND")


def touch(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"")
    return path


class NoiseTests(unittest.TestCase):
    def test_matches_official_stream(self):
        for seed in (0, 42, (1 << 64) - 1):
            digest = hashlib.sha256(f"{seed}:base_video".encode()).digest()
            g = torch.Generator("cpu").manual_seed(
                int.from_bytes(digest[:8], "little") & ((1 << 63) - 1)
            )
            expected = torch.randn((1, 48, 2, 3, 4), generator=g)[0]
            torch.testing.assert_close(
                bridge.noise((48, 2, 3, 4), seed, "base_video"),
                expected,
                rtol=0,
                atol=0,
            )

    def test_streams_differ(self):
        self.assertFalse(
            torch.equal(
                bridge.noise((8,), 1, "base_video"), bridge.noise((8,), 1, "base_audio")
            )
        )


@unittest.skipUnless(BACKEND, "set MAGI2_BACKEND")
class BridgeTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.models = self.root / "models"
        for name in bridge.TOKENIZER_FILES:
            touch(self.models / "text_encoder" / name)
        touch(self.models / "Wan2.2_VAE.pth")
        touch(self.models / "turbo_vae" / "config.json")
        touch(self.models / "turbo_vae" / "model.safetensors")
        touch(self.models / "MAGI-2-INT4-ConvRot" / "audio_latent_stats.safetensors")
        touch(self.models / "ear_vae.pyt")

    def prepare_args(self, *extra):
        prompt = self.root / "prompt.txt"
        prompt.write_text("  a small test  \n", encoding="utf-8")
        return [
            "prepare", "--backend", BACKEND, "--models", str(self.models), "--prompt-file", str(prompt),
            "--seed", "7", "--width", "64", "--height", "32", "--frames", "2", "--audio-tokens", "5",
            "--out", str(self.root / "cond.safetensors"), *extra,
        ]  # fmt: skip

    def test_prepare_text_only(self):
        text = bridge.backend_module(BACKEND, "text")
        features = torch.arange(3 * 5120).reshape(3, 5120).bfloat16()
        with patch.object(text, "encode_text", return_value=features) as encode:
            self.assertEqual(bridge.main(self.prepare_args()), 0)
        encode.assert_called_once_with(
            self.models / "text_encoder", "a small test", "cpu"
        )
        out = load_file(self.root / "cond.safetensors")
        self.assertEqual(sorted(out), ["audio", "text", "video"])
        self.assertEqual(
            {k: tuple(v.shape) for k, v in out.items()},
            {"text": (3, 5120), "video": (48, 2, 2, 4), "audio": (5, 64)},
        )
        self.assertTrue(
            all(v.dtype == torch.float32 and v.is_contiguous() for v in out.values())
        )
        torch.testing.assert_close(
            out["audio"], bridge.noise((5, 64), 7, "base_audio"), rtol=0, atol=0
        )

    def test_prepare_first_frame_uses_backend_preprocessing(self):
        from PIL import Image

        image = self.root / "first.png"
        Image.new("RGB", (100, 90), (255, 0, 0)).save(image)
        seen = []

        def encoder(pixels):
            seen.append(pixels)
            return torch.zeros(1, 48, 1, 2, 4)

        text = bridge.backend_module(BACKEND, "text")
        vae = bridge.backend_module(BACKEND, "vae2_2")
        with (
            patch.object(text, "encode_text", return_value=torch.zeros(1, 5120)),
            patch.object(vae, "load_encoder", return_value=encoder),
        ):
            self.assertEqual(bridge.main(self.prepare_args("--image", str(image))), 0)
        self.assertEqual(
            load_file(self.root / "cond.safetensors")["first_frame"].shape,
            (48, 1, 2, 4),
        )
        self.assertEqual(seen[0].shape, (1, 3, 32, 64))
        self.assertEqual(seen[0][0, :, 0, 0].tolist(), [1, -1, -1])

    def test_failures_leave_no_output(self):
        (self.models / "text_encoder" / "tokenizer.json").unlink()
        self.assertEqual(bridge.main(self.prepare_args()), 1)
        self.assertFalse((self.root / "cond.safetensors").exists())

    def test_generate_checks_decoders_before_text_encoding(self):
        (self.models / "ear_vae.pyt").unlink()
        text = bridge.backend_module(BACKEND, "text")
        with patch.object(text, "encode_text") as encode:
            self.assertEqual(bridge.main(self.prepare_args("--require-decoder")), 1)
        encode.assert_not_called()
        self.assertFalse((self.root / "cond.safetensors").exists())

    def test_unavailable_mps_stops_before_prompt_encoding(self):
        with (
            patch.object(torch.backends.mps, "is_available", return_value=False),
            patch.object(bridge, "prepare") as encode,
        ):
            self.assertEqual(
                bridge.main(self.prepare_args("--require-decoder", "--mps-decode")),
                1,
            )
        encode.assert_not_called()
        self.assertFalse((self.root / "cond.safetensors").exists())

    def test_only_the_video_decoder_uses_mps(self):
        latents = self.root / "latents.safetensors"
        save_file(
            {"video": torch.zeros(48, 2, 4, 4), "audio": torch.zeros(18, 64)}, latents
        )
        media = bridge.backend_module(BACKEND, "media")
        with (
            patch.object(torch.backends.mps, "is_available", return_value=True),
            patch.object(media, "decode_video") as video,
            patch.object(media, "decode_audio") as audio,
            patch.object(bridge, "mux"),
        ):
            status = bridge.main(
                [
                    "decode",
                    "--backend",
                    BACKEND,
                    "--models",
                    str(self.models),
                    "--fps",
                    "12.5",
                    "--input",
                    str(latents),
                    "--out",
                    str(self.root / "sample.mp4"),
                    "--tile-size",
                    "128",
                    "--mps-decode",
                ]
            )
        self.assertEqual(status, 0)
        self.assertEqual(video.call_args.args[3], "mps")
        self.assertEqual(video.call_args.kwargs["tile_size"], 128)
        self.assertEqual(audio.call_args.args[3], "cpu")

    def test_decode_and_mux(self):
        class Windows:
            first = step = 7

            def windows(self, latent):
                frames = latent[0, :3].repeat_interleave(4, dim=1)[:, 3:]
                yield F.interpolate(frames, scale_factor=16, mode="nearest")

        turbo = bridge.backend_module(BACKEND, "turbo_vaed")
        ear = bridge.backend_module(BACKEND, "ear_vae")
        latents = self.root / "latents.safetensors"
        generator = torch.Generator().manual_seed(1)
        # Two latent frames give five frames, plus the repeated tail at 25 fps.
        save_file(
            {
                "video": torch.rand((48, 2, 4, 4), generator=generator) * 2 - 1,
                "audio": torch.zeros(18, 64),
            },
            latents,
        )
        wave = torch.sin(torch.arange(18 * 1024) * 0.05).repeat(1, 2, 1) * 0.5
        for fps, count in ((12.5, 5), (25.0, 6)):
            out = self.root / f"clip-{count}.mp4"
            with (
                patch.object(turbo, "load_decoder", return_value=Windows()),
                patch.object(ear, "decode", return_value=wave),
            ):
                self.assertEqual(bridge.main([
                    "decode", "--backend", BACKEND, "--models", str(self.models), "--fps", str(fps),
                    "--input", str(latents), "--out", str(out),
                ]), 0)  # fmt: skip
            ffmpeg = bridge.ffmpeg_executable()
            info = subprocess.run(
                [ffmpeg, "-i", str(out)], capture_output=True, text=True
            ).stderr
            for expected in (
                "Video: h264",
                "64x64",
                f"{fps:.2f} fps" if fps % 1 else f"{fps:g} fps",
                "Audio: aac",
                "44100 Hz, stereo",
            ):
                self.assertIn(expected, info)
            raw = subprocess.run(
                [ffmpeg, "-loglevel", "error", "-i", str(out), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                capture_output=True, check=True,
            ).stdout  # fmt: skip
            self.assertEqual(len(raw), count * 64 * 64 * 3)
        self.assertEqual(
            sorted(p.name for p in self.root.glob("*.mp4")),
            ["clip-5.mp4", "clip-6.mp4"],
        )

    def test_ffmpeg_failure_is_reported(self):
        frames = torch.zeros(2, 15, 15, 3)  # odd dimensions are invalid for yuv420p
        with self.assertRaisesRegex(RuntimeError, "ffmpeg failed"):
            bridge.mux(self.root / "bad.mp4", frames, torch.zeros(2, 44100), 25.0)
        self.assertFalse((self.root / "bad.mp4").exists())


if __name__ == "__main__":
    unittest.main()
