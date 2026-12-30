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
from unittest.mock import Mock, patch

import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

sys.dont_write_bytecode = True

import bridge  # noqa: E402
import qwen_metal  # noqa: E402
import turbo_metal  # noqa: E402

BACKEND = os.environ.get("MAGI2_BACKEND")


def touch(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"")
    return path


class ProjectionTests(unittest.TestCase):
    def test_install_only_replaces_qwen_projections(self):
        with torch.device("meta"):
            layer = torch.nn.Sequential(
                torch.nn.Linear(5120, 10240, bias=False),
                torch.nn.Linear(5120, 48, bias=False),
                torch.nn.Linear(5120, 1024, bias=True),
                torch.nn.Linear(6144, 17408, bias=False),
            )
        with patch.object(torch.mps, "compile_shader"):
            self.assertEqual(qwen_metal.install([layer]), [{"0.weight"}])
        self.assertIsInstance(layer[0], qwen_metal.Projection)
        for op in list(layer)[1:]:
            self.assertIsInstance(op, torch.nn.Linear)

    def test_invalid_weight_cannot_reach_shader(self):
        x = torch.zeros((1, 5120), dtype=torch.bfloat16)
        for shape in ((7, 5120), (5120,), (1024, 5120)):
            with self.subTest(shape=shape), self.assertRaises(ValueError):
                qwen_metal.Projection(torch.empty(shape, dtype=x.dtype), None)(x)

    @unittest.skipUnless(os.environ.get("MAGI2_TEST_METAL") == "1", "local M5 test")
    def test_projections_match_cpu_with_partial_tiles(self):
        g = torch.Generator().manual_seed(42)
        with torch.inference_mode(), torch.device("meta"):
            layers = [
                torch.nn.Sequential(torch.nn.Linear(k, n, bias=False))
                for n, k in sorted(qwen_metal.PROJECTIONS)
            ]
        with torch.inference_mode():
            qwen_metal.install(layers)
            for layer in layers:
                op = layer[0]
                op.shader = Mock(wraps=op.shader)
                n, k = op.weight.shape
                with self.subTest(n=n, k=k):
                    weight = torch.randn((n, k), dtype=torch.bfloat16, generator=g)
                    op.load_state_dict({"weight": weight.to("mps")}, assign=True)
                    lengths = (9, 65) if n != 1024 else (9, 63, 64, 65, 512, 513)
                    for rows in lengths:
                        with self.subTest(rows=rows):
                            x = torch.randn(
                                (1, rows, k), dtype=torch.bfloat16, generator=g
                            )
                            expected = F.linear(x, weight).view(torch.int16)
                            self.assertTrue(
                                torch.equal(op(x).view(torch.int16), expected)
                            )
                            packed = 64 <= rows <= 512
                            self.assertEqual(
                                op.shader.qwen_pack.call_count, 2 if packed else 0
                            )
                            self.assertEqual(
                                op.shader.qwen_partials.call_count, int(packed)
                            )
                            self.assertEqual(
                                op.shader.qwen_reduce.call_count, int(packed)
                            )
                            self.assertEqual(
                                op.shader.qwen_bf16.call_count, int(not packed)
                            )
                            op.shader.reset_mock()
                    op.to_empty(device="meta")

    def test_qwen_convolution_defers_other_cpu_calls(self):
        x = torch.arange(32, dtype=torch.float32).reshape(1, 4, 8)
        w = torch.ones((4, 1, 4))
        cpu = F.conv1d(x, weight=w, bias=None, padding=3, groups=4)
        with patch.object(torch.mps, "compile_shader") as compile_shader:
            with qwen_metal.CausalConv1d():
                self.assertTrue(
                    torch.equal(
                        F.conv1d(x, weight=w, bias=None, padding=3, groups=4), cpu
                    )
                )
            x = torch.ones((1, 10240, 1), dtype=torch.bfloat16, requires_grad=True)
            w = torch.ones((10240, 1, 4), dtype=torch.bfloat16)
            with qwen_metal.CausalConv1d():
                out = F.conv1d(x, weight=w, bias=None, padding=3, groups=10240)
            self.assertTrue(out.requires_grad)
            compile_shader.return_value.qwen_causal.assert_not_called()

    @torch.inference_mode()
    def test_qwen_convolution_defers_tensor_overrides_and_sparse_layouts(self):
        class CustomTensor(torch.Tensor):
            pass

        x = torch.ones((1, 10240, 1), dtype=torch.bfloat16)
        w = torch.ones((10240, 1, 4), dtype=torch.bfloat16)
        with patch.object(torch.mps, "compile_shader") as compile_shader:
            mode = qwen_metal.CausalConv1d()
            for features, weight in (
                (x.as_subclass(CustomTensor), w),
                (x, w.as_subclass(CustomTensor)),
                (x.to_sparse(), w),
                (x, w.to_sparse()),
            ):
                with patch.object(torch, "conv1d") as fallback:
                    kwargs = dict(weight=weight, bias=None, padding=3, groups=10240)
                    result = mode.__torch_function__(fallback, (), (features,), kwargs)
                    fallback.assert_called_once_with(features, **kwargs)
                    self.assertIs(result, fallback.return_value)
            compile_shader.return_value.qwen_causal.assert_not_called()

    @unittest.skipUnless(os.environ.get("MAGI2_TEST_METAL") == "1", "local M5 test")
    def test_qwen_causal_output_includes_both_padded_ends(self):
        g = torch.Generator().manual_seed(67)
        convolution = qwen_metal.CausalConv1d()
        convolution.shader = Mock(wraps=convolution.shader)
        w = torch.randn((10240, 1, 4), dtype=torch.bfloat16, generator=g)
        w[0, 0] = torch.tensor([2**24, 1, 1, -(2**24)], dtype=torch.bfloat16)
        with torch.inference_mode():
            for rows in (1, 3, 9, 330):
                with self.subTest(rows=rows):
                    x = torch.randn(
                        (1, rows, 10240), dtype=torch.bfloat16, generator=g
                    ).transpose(1, 2)
                    x[0, 0].fill_(1)
                    expected = F.conv1d(x, weight=w, bias=None, padding=3, groups=10240)
                    with convolution:
                        actual = F.conv1d(
                            x, weight=w, bias=None, padding=3, groups=10240
                        )
                    convolution.shader.qwen_causal.assert_called_once()
                    convolution.shader.qwen_causal.reset_mock()
                    self.assertEqual(actual.shape, (1, 10240, rows + 3))
                    self.assertTrue(
                        torch.equal(
                            actual.view(torch.int16), expected.view(torch.int16)
                        )
                    )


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

    def test_prepare_mps_text_routes_to_fast_encoder(self):
        features = torch.arange(3 * 5120).reshape(3, 5120).bfloat16()
        with (
            patch.object(torch.backends.mps, "is_available", return_value=True),
            patch.object(bridge, "encode_text_fast", return_value=features) as fast_enc,
        ):
            self.assertEqual(bridge.main(self.prepare_args("--mps-text")), 0)
        fast_enc.assert_called_once()
        self.assertEqual(fast_enc.call_args.args[1], self.models / "text_encoder")
        self.assertEqual(fast_enc.call_args.args[2], "a small test")
        self.assertEqual(fast_enc.call_args.args[3], "mps")

    def test_prepare_refiner_and_combined_pass(self):
        prompt = self.root / "prompt.txt"
        prompt.write_text("  a small test  \n", encoding="utf-8")
        ref_out = self.root / "refiner.safetensors"
        fake_encoded = {
            "base": torch.ones(4, 5120, dtype=torch.bfloat16),
            "pos": torch.ones(3, 5120, dtype=torch.bfloat16) * 2,
            "neg": torch.ones(5, 5120, dtype=torch.bfloat16) * 3,
        }
        with (
            patch.object(torch.backends.mps, "is_available", return_value=True),
            patch.object(
                bridge, "encode_refiner_texts", return_value=fake_encoded
            ) as enc,
        ):
            self.assertEqual(
                bridge.main(
                    self.prepare_args("--mps-text", "--refiner-out", str(ref_out))
                ),
                0,
            )
        enc.assert_called_once()
        self.assertTrue(enc.call_args.kwargs["include_base"])
        self.assertTrue(enc.call_args.kwargs["include_neg"])
        self.assertEqual(load_file(ref_out)["pos"].shape, (3, 5120))
        self.assertEqual(load_file(ref_out)["neg"].shape, (5, 5120))
        self.assertEqual(
            load_file(self.root / "cond.safetensors")["text"].shape, (4, 5120)
        )

        ref_only = self.root / "refiner-only.safetensors"
        with patch.object(
            bridge,
            "encode_refiner_texts",
            return_value={"pos": torch.ones(2, 5120, dtype=torch.bfloat16)},
        ) as enc2:
            self.assertEqual(
                bridge.main(
                    [
                        "prepare-refiner",
                        "--backend",
                        BACKEND,
                        "--models",
                        str(self.models),
                        "--prompt-file",
                        str(prompt),
                        "--no-neg",
                        "--out",
                        str(ref_only),
                    ]
                ),
                0,
            )
        self.assertFalse(enc2.call_args.kwargs["include_neg"])
        self.assertEqual(sorted(load_file(ref_only)), ["pos"])

    def test_refiner_normalises_json_and_only_splits_cjk_after_base_tokens(self):
        from types import SimpleNamespace
        from tokenizers import Tokenizer, models, pre_tokenizers

        tokenizer = Tokenizer(models.WordLevel({"[UNK]": 0}))
        tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
        sample = "cat 猫です"

        def tokens():
            return [
                token for token, _ in tokenizer.pre_tokenizer.pre_tokenize_str(sample)
            ]

        self.assertEqual(tokens(), ["cat", "猫です"])
        compact = bridge.preview_tokenizer(SimpleNamespace(backend_tokenizer=tokenizer))
        self.assertEqual(tokens(), ["cat", "猫", "で", "す"])
        self.assertEqual(bridge.normalise_preview(sample, compact), sample)
        value = '{"global_layer":{"description":"a quiet pond","context":"rain"}}'
        rendered = bridge.normalise_preview(value, compact)
        self.assertIn("context: rain", rendered)
        self.assertIn("a quiet pond", rendered)
        self.assertNotIn("global_layer", rendered)
        for plain in ('{"label":"x"}', '["雨"]', '"test"', "1", "true", "{broken"):
            self.assertEqual(bridge.normalise_preview(plain, compact), plain)

    def test_quantised_readers_do_not_take_the_bf16_shortcut(self):
        import transformers

        text = bridge.backend_module(BACKEND, "text")

        class Quantised(text._Weights):
            def __init__(self):
                pass

        with (
            patch.object(
                transformers.Qwen3_5TextConfig, "from_pretrained", return_value=object()
            ),
            patch.object(text, "_reader", return_value=Quantised()),
        ):
            self.assertIsNone(
                bridge._encode_sequences_fast(text, self.models, [], "cpu")
            )
            with self.assertRaisesRegex(ValueError, "BF16"):
                bridge._encode_sequences_fast(text, self.models, [], "cpu", metal=True)

    def test_metal_text_keeps_the_encoder_on_cpu(self):
        features = torch.ones(1, 5120, dtype=torch.bfloat16)
        with (
            patch.object(torch.backends.mps, "is_available", return_value=True),
            patch.object(bridge, "encode_text_fast", return_value=features) as encode,
        ):
            self.assertEqual(bridge.main(self.prepare_args("--metal-text")), 0)
        self.assertEqual(encode.call_args.args[-1], "cpu")
        self.assertTrue(encode.call_args.kwargs["metal"])

    def test_empty_text_encoder_is_rejected_before_creating_a_worker_pool(self):
        from types import SimpleNamespace

        import transformers

        text = bridge.backend_module(BACKEND, "text")
        with (
            patch.object(
                transformers.Qwen3_5TextConfig,
                "from_pretrained",
                return_value=SimpleNamespace(num_hidden_layers=0),
            ),
            patch.object(text, "_reader", return_value=object.__new__(text._Weights)),
            self.assertRaisesRegex(ValueError, "at least one layer"),
        ):
            bridge._encode_sequences_fast(text, self.models, [], "cpu")

    def test_combined_prepare_stages_both_files_before_publication(self):
        refiner = self.root / "refiner.safetensors"
        features = {"pos": torch.ones(2, 5120), "base": torch.ones(3, 5120)}
        with (
            patch.object(bridge, "encode_refiner_texts", return_value=features),
            patch(
                "safetensors.torch.save_file", side_effect=[None, OSError("full")]
            ) as save,
            patch.object(bridge.os, "link") as link,
        ):
            self.assertEqual(
                bridge.main(self.prepare_args("--refiner-out", str(refiner))), 1
            )
        self.assertEqual(save.call_count, 2)
        link.assert_not_called()
        self.assertFalse((self.root / "cond.safetensors").exists())
        self.assertFalse(refiner.exists())

    def test_existing_outputs_and_aliases_are_preserved(self):
        out = self.root / "cond.safetensors"
        out.write_bytes(b"keep")
        with self.assertRaises(FileExistsError):
            bridge._save_outputs(({"text": torch.zeros(1)}, out))
        self.assertEqual(out.read_bytes(), b"keep")
        out.unlink()
        with patch.object(bridge, "encode_refiner_texts") as encode:
            self.assertEqual(
                bridge.main(self.prepare_args("--refiner-out", str(out))), 1
            )
            encode.assert_not_called()
        self.assertFalse(out.exists())
        symlink = self.root / "alias"
        symlink.symlink_to(out)
        with self.assertRaises(FileExistsError):
            bridge._save_outputs(({"text": torch.zeros(1)}, symlink))
        self.assertTrue(symlink.is_symlink())
        self.assertFalse(out.exists())

    def test_refiner_preserves_duration_and_uses_the_selected_audio_statistics(self):
        stats_file = "audio_latent_stats.safetensors"
        (self.models / "MAGI-2-INT4-ConvRot" / stats_file).unlink()
        stats = touch(self.models / "MAGI-2-W4A8-ConvRot" / stats_file)
        latents = self.root / "latents.safetensors"
        save_file(
            {"video": torch.zeros(48, 33, 2, 2), "audio": torch.zeros(224, 64)}, latents
        )
        frames = torch.arange(130).reshape(130, 1, 1, 1)
        media = bridge.backend_module(BACKEND, "media")

        def decode(fps):
            return bridge.main(
                [
                    "decode",
                    "--backend",
                    BACKEND,
                    "--models",
                    str(self.models),
                    "--fps",
                    str(fps),
                    "--input",
                    str(latents),
                    "--out",
                    str(self.root / "test.mp4"),
                    "--audio-stats",
                    str(stats),
                    "--decimate-refiner",
                ]
            )

        with (
            patch.object(media, "decode_video", return_value=frames) as video,
            patch.object(
                media,
                "decode_audio",
                return_value={"waveform": torch.zeros(1, 2, 230000)},
            ) as audio,
            patch.object(bridge, "mux") as mux,
        ):
            self.assertEqual(decode(25), 1)
            video.assert_not_called()
            self.assertEqual(decode(12.5), 0)
        self.assertEqual(audio.call_args.args[1], stats)
        self.assertEqual(video.call_args.args[2], 25)
        self.assertEqual(mux.call_args.args[-1], 12.5)
        self.assertTrue(torch.equal(mux.call_args.args[1], frames[::2]))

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
            for option in ("--mps-decode", "--metal-decode"):
                with self.subTest(option=option):
                    self.assertEqual(
                        bridge.main(self.prepare_args("--require-decoder", option)), 1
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

    def test_metal_decoder_rejects_unsupported_layers_before_compilation(self):
        for layer in (
            torch.nn.Conv3d(48, 12, 3, padding=1),
            torch.nn.Conv2d(128, 128, 3, padding=1, groups=2),
            torch.nn.Conv2d(64, 10, 3, padding=1),
            torch.nn.Conv2d(64, 64, 3, padding=1, bias=False),
            torch.nn.Conv2d(64, 64, 3, padding=1).half(),
        ):
            with self.subTest(layer=layer), self.assertRaises(ValueError):
                turbo_metal.Convolution(layer, {}, "")

    def test_metal_decoder_preserves_cpu_audio_and_uses_the_planned_tiles(self):
        latents = self.root / "latents.safetensors"
        video = torch.zeros((48, 2, 3, 4))
        save_file({"audio": torch.zeros((3, 64)), "video": video}, latents)
        media = bridge.backend_module(BACKEND, "media")
        with (
            patch.object(torch.backends.mps, "is_available", return_value=True),
            patch.object(turbo_metal, "decode") as decode,
            patch.object(media, "decode_audio") as audio,
            patch.object(bridge, "mux"),
        ):
            args = [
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
                str(self.root / "movie.mp4"),
                "--tile-size",
                "128",
                "--metal-decode",
            ]
            self.assertEqual(bridge.main(args), 0)
        self.assertTrue(torch.equal(decode.call_args.args[3], video))
        self.assertEqual(decode.call_args.args[4:], (12.5, 128))
        self.assertEqual(audio.call_args.args[3], "cpu")

    @unittest.skipUnless(os.environ.get("MAGI2_TEST_METAL") == "1", "local M5 test")
    def test_turbo_matches_cpu_including_time_edges_and_partial_rows(self):
        codec = bridge.backend_module(BACKEND, "turbo_vaed")
        rng = torch.Generator().manual_seed(42)
        with torch.inference_mode():
            model = torch.nn.ModuleList(
                [
                    codec._Conv(64, 12),
                    codec._Conv(128, 128),
                    codec._Conv(128, 64, 1),
                    codec._Conv(256, 512, (3, 1, 1)),
                    torch.nn.Conv2d(128, 128, 3, padding=1),
                ]
            ).eval()
            inputs = [
                torch.randn((1, 64, 3, 17, 36), generator=rng),
                torch.randn((1, 128, 1, 17, 11), generator=rng),
                torch.randn((1, 128, 2, 16, 12), generator=rng),
                torch.randn((1, 256, 3, 13, 9), generator=rng),
                torch.randn((3, 128, 17, 11), generator=rng),
            ]
            expected = [m(x) for m, x in zip(model, inputs)]
            turbo_metal.install(model, codec)
            for m, x, ref in zip(model, inputs, expected):
                self.assertIsInstance(m, turbo_metal.Convolution)
                torch.testing.assert_close(m(x), ref, rtol=0, atol=0)
                with self.assertRaises(ValueError):
                    m(x.half())
                with self.assertRaises(ValueError):
                    m(x[:, :-1])

    def test_turbo_activations_visit_incomplete_vectors_per_worker(self):
        indices = turbo_metal.scalar_tail_indices
        self.assertEqual(indices(31, 6), list(range(24, 31)))
        self.assertEqual(indices(147456, 6), [])
        self.assertEqual(indices(1048576, 4), [])
        self.assertEqual(
            indices(1048576, 6),
            [
                174760,
                174761,
                174762,
                349523,
                349524,
                349525,
                524286,
                524287,
                524288,
                699049,
                699050,
                699051,
                873812,
                873813,
                873814,
                1048575,
            ],
        )

    @unittest.skipUnless(os.environ.get("MAGI2_TEST_METAL") == "1", "local M5 test")
    def test_turbo_vector_relu_preserves_nan_and_signed_zero_behaviour(self):
        codec = bridge.backend_module(BACKEND, "turbo_vaed")
        norm = turbo_metal.Normalise(codec)
        x = torch.tensor(
            [
                0.0,
                -0.0,
                float("nan"),
                -float("nan"),
                float("inf"),
                -float("inf"),
                1.0,
                -1.0,
            ]
        )
        actual = x.to("mps")
        norm.shader.turbo_activate(actual, norm.RELU, threads=(8,), group_size=(8,))
        self.assertTrue(
            torch.equal(actual.cpu().view(torch.int32), x.relu().view(torch.int32))
        )

    @unittest.skipUnless(os.environ.get("MAGI2_TEST_METAL") == "1", "local M5 test")
    def test_turbo_normalisation_preserves_cpu_reduction_and_activation_tails(self):
        codec = bridge.backend_module(BACKEND, "turbo_vaed")
        norm = turbo_metal.Normalise(codec)
        rng = torch.Generator().manual_seed(123)
        with torch.inference_mode():
            for shape in (
                (1, 64, 3, 16, 16),
                (1, 128, 25, 36, 44),
                (1, 128, 4, 28, 32),
                (1, 256, 5, 16, 16),
                (1, 256, 1, 9, 11),
                (1, 512, 8, 16, 16),
            ):
                x = torch.randn(shape, generator=rng)
                x.flatten()[1:3] = torch.tensor([0.0, -0.0])
                x.flatten()[-1] = -0.0
                for op, activation in (
                    (norm.NONE, lambda v: v),
                    (norm.RELU, torch.relu),
                    (norm.SILU, F.silu),
                ):
                    with self.subTest(shape=shape, op=op):
                        eps = 1e-6 if op == norm.NONE else 1e-8
                        expected = activation(codec._norm(x, eps))
                        actual = norm(x.to("mps"), op, eps).cpu()
                        self.assertTrue(
                            torch.equal(
                                actual.view(torch.int32), expected.view(torch.int32)
                            )
                        )

    @unittest.skipUnless(os.environ.get("MAGI2_TEST_METAL") == "1", "local M5 test")
    def test_turbo_residual_windows_match_before_pixel_conversion(self):
        codec = bridge.backend_module(BACKEND, "turbo_vaed")

        class Tiny(torch.nn.Module):
            first = step = 7
            forward = codec.TurboDecoder.forward
            windows = codec.TurboDecoder.windows

            def __init__(self):
                super().__init__()
                self.conv_in = codec._Conv(48, 64)
                self.mid_block = codec._Block(64, 64, 1)
                self.up_blocks = torch.nn.ModuleList(
                    [
                        codec._Block(64, 128, 1, upscale=True, temporal=True),
                        codec._Block(128, 64, 1, upscale=True, temporal=True),
                    ]
                )
                self.conv_out = codec._Conv(64, 12)

        with torch.inference_mode(), torch.random.fork_rng(devices=[]):
            torch.manual_seed(9)
            model = Tiny().eval()
            z = torch.randn(1, 48, 9, 4, 8)
            expected = tuple(model.windows(z))
            decoder = turbo_metal.Decoder(model, codec)
            actual = tuple(decoder.windows(z))
            self.assertEqual([c.shape[1] for c in actual], [25, 8])
            for a, b in zip(actual, expected, strict=True):
                self.assertTrue(
                    torch.equal(
                        a.contiguous().view(torch.int32),
                        b.contiguous().view(torch.int32),
                    )
                )

    def test_turbo_rejects_different_spatial_resampling(self):
        codec = bridge.backend_module(BACKEND, "turbo_vaed")
        block = codec._Upsample(64, False)
        block.resample[0] = torch.nn.Upsample(scale_factor=2, mode="bilinear")
        with self.assertRaisesRegex(ValueError, "spatial upsampler"):
            turbo_metal.install(block, codec)

    @unittest.skipUnless(os.environ.get("MAGI2_TEST_METAL") == "1", "local M5 test")
    def test_turbo_folds_only_exact_pixel_doubling_into_the_convolution(self):
        codec = bridge.backend_module(BACKEND, "turbo_vaed")
        rng = torch.Generator().manual_seed(123)
        with torch.inference_mode():
            for temporal, width in [(False, 1), (False, 11), (True, 16)]:
                with self.subTest(temporal=temporal, width=width):
                    block = codec._Upsample(64, temporal).eval()
                    x = torch.randn((1, 64, 5, 7, width), generator=rng)
                    expected = [block(x, first) for first in (True, False)]
                    turbo_metal.install(block, codec)
                    self.assertIsInstance(block.resample[0], torch.nn.Identity)
                    for first, y in zip((True, False), expected):
                        torch.testing.assert_close(block(x, first), y, rtol=0, atol=0)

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
