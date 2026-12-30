# mmh3-magi2

An experimental Rust harness for [Sand AI MAGI-2](https://github.com/SandAI-org/MAGI-2) on Apple silicon. It streams the [full INT4 ConvRot checkpoint](https://huggingface.co/mesmertech/MAGI-2-INT4-ConvRot/tree/8896fed3ef8ee20b12bc317a4283e4247e6931da) from local storage and samples video and audio together on Metal.

**Measured on an M5 Max with 128 GiB of unified memory and an internal SSD.**
- **Reference 16-step baseline (revision `fe0f153`)**: 41 frames at 896 × 512 and 3.28 seconds of stereo audio took 64 minutes 13 seconds end-to-end (~235 s per 40-layer step).
- **Current Metal 4 MPP + zero-copy streaming build** (`--experts-per-batch 32 --ram-cache-layers 0`, single 40-layer step at 896 × 512 · 41 frames): **83.81 s** active (~2.8× faster per step, **6.56 GiB** MLX peak, ~2 GiB RSS; cosine similarity 0.9988 video / 0.9997 audio vs BF16 reference).
- **End-to-end 5.2-second clip (640 × 352, 65 frames at 12.5 fps, 44.1 kHz stereo AAC)** with `--fast --step-cache 0.22 --experts-per-batch 32 --ram-cache-layers 0 --mps-decode`: **12 minutes 32 seconds** active sampling (3 step-cache hits, **7.80 GiB** MLX peak, **2.54 GiB** peak RSS) + **24.1 s** MPS decoding (**12 minutes 57 seconds** sample + decode; 17 minutes 00 seconds including 243.8 s CPU prompt encoding).
- **End-to-end 3.28-second clip (896 × 512, 41 frames at 12.5 fps)** with `--fast --step-cache 0.22 --experts-per-batch 32 --ram-cache-layers 0 --mps-decode`: **14 minutes 49 seconds** active sampling + **48.4 s** MPS decoding (SSIM 0.8724 / PSNR 25.07 dB vs the 16-step Euler reference).

The minimum system memory remains unmeasured, though the default streaming path (`--ram-cache-layers 0`) keeps active MLX allocations under 8 GiB across multi-step runs.

**Model terms** — Read the [MAGI Model Community License Agreement](licences/MAGI-2.txt), including its restrictions on commercial use, model training and acceptable use, and the [upstream notice](NOTICE) before using the model. Copyright © 2026 SANDAI PTE. LIMITED. All rights reserved. This is an independent implementation. No model weights are included.

## Try it without weights

Use an Apple silicon Mac with macOS 26.2 or later, full Xcode with the Metal Toolchain component, and Nix with flakes. The Rust and Python dependencies are pinned. The Apple SDK and Metal compiler come from the selected local Xcode installation. A first build compiles MLX from source.

```sh
xcrun --sdk macosx metal --version
nix run .#magi2 -- plan --width 640 --height 352 --seconds 5
nix run . -- verify
nix run . -- verify --pipeline
```

If Xcode reports a missing Metal toolchain, install it in Xcode Settings under Components. The build needs a local Darwin builder with access to Xcode and its mounted toolchain.

The lightweight `magi2` package contains the native CLI. The default package also supplies the pinned Python environment, the [reference backend](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper/tree/4ce06d8a6962b66ae15bd92aca74572e2e00354a) and FFmpeg. After Nix setup, `verify` runs offline. It creates a temporary checkpoint and compares two Euler steps with the CPU reference for both text and first-frame conditioning at expert batch sizes 1, 3 and 8. It also checks the ten-step sampler at batch size 3 for both inputs. It measures relative L2 error on the update from the initial noise and requires the supplied first frame to remain unchanged.

`--pipeline` also checks a 40-layer step against analytically derived video and audio latents. It then runs `generate` twice at 32 × 32 pixels with a single step and synthetic encoders, transformer and decoders. It decodes both MP4s and checks the video frame counts and the length of the stereo audio. It needs a temporary directory on a volume that supports sparse files, such as APFS. The temporary shards have the full model's logical dimensions and use very little physical storage. Their timings and memory use do not predict performance with trained weights.

## Plan storage before downloading

```sh
models=/Volumes/fast-ssd/magi2
nix run . -- weights --models "$models" --i2v
```

This queries Hugging Face metadata, checks existing file sizes and reports free space on the target volume. The tested text-to-video setup occupied 301.46 GB with the BF16 Qwen encoder. Adding the first-frame encoder brings the total to about 304 GB. Allow additional space for downloads, outputs and system use. The 41 transformer shards alone contain 244,853,249,152 bytes of tensor data. Reading every weight once per step would move about 3.92 TB across 16 steps. This is a read budget. Actual disk traffic depends on routing and file caching.

Only add `--download` to fetch weights. Omit `--i2v` if you only want text-to-video. You can reuse an existing directory created by the pinned wrapper's INT4 downloader.

```sh
nix run . -- weights --models "$models" --i2v --download
nix run .#magi2 -- check --model "$models/MAGI-2-INT4-ConvRot"
nix run . -- verify --expert-shard "$models/MAGI-2-INT4-ConvRot/model-00004-of-00041.safetensors"
```

`check` validates the index, shard lengths, tensor ranges, shapes, dtypes and quantisation metadata without reading the full payload. It does not verify checksums. The optional expert check reads the first expert's gate, up and down projections in layer 2 and compares them with PyTorch. MAGI-2 Preview and other quantisation formats have different layouts.

## Generate a clip

```sh
printf '%s\n' 'A red paper boat drifts across a quiet pond. Soft rain falls.' > prompt.txt
nix run . -- generate --models "$models" --prompt-file prompt.txt \
  --width 640 --height 352 --seconds 5 --fps 12.5 --steps 16 \
  --seed 42 --out boat.mp4
```

For a shorter run, replace `--steps 16` with `--fast`, optionally add `--step-cache 0.22` (adaptive first-block residual caching for middle steps), `--experts-per-batch 32`, and `--mps-decode` for GPU video decoding, and choose a new output file.

```sh
nix run . -- generate --models "$models" --prompt-file prompt.txt \
  --width 640 --height 352 --seconds 5 --fps 12.5 --fast \
  --step-cache 0.22 --experts-per-batch 32 --mps-decode \
  --seed 42 --out boat-fast.mp4
```

The default still uses 16 Euler steps with `--step-cache 0` and CPU decoding. An explicit `--steps N` keeps the original Euler schedule. The experimental `--fast` mode follows the [ten-step schedule from hibalos](https://github.com/hibalos/magi2-single-gpu-bench#readme). Both modalities follow the same clock, `u = (1 − i / 10)^1.25`, with shifts of 7 for video and 3 for audio. Video uses Euler throughout. Audio uses variable-step Adams–Bashforth with the interval ratio capped at 1.2, falling back to Euler on the first and last updates. `--step-cache` compares the outer-block residual change across consecutive steps and reuses the middle 36-layer residual when accumulated drift stays within threshold (boundary steps `0, 1, N-2, N-1` are formally guaranteed never to skip). `--mps-decode` decodes video latents on the Apple GPU via PyTorch MPS (pixels differ slightly from CPU decoding; audio stays identical). `--ram-cache-layers N` optionally pins dense weights and `N` routed MoE layers in unified RAM (~6.4 GiB each) across steps; keeping the default `0` streams weights with minimal RAM. Motion, fine detail and sound can change under `--fast` or `--step-cache` even at the same seed.

Add `--image frame.png` for first-frame conditioning. Use a PNG or JPEG. The output directory must exist. The CLI refuses to overwrite an output and publishes the MP4 only after decoding succeeds.

Use `--tile-size 128` to reduce decoder memory. The default is 512 pixels. The decoder accepts zero for full frames or multiples of 16 starting at 32. In a test on the same 41-frame latents at 896 × 512, peak decoder footprint fell from 43.54 GiB to 6.65 GiB at 128 pixels. Smaller tiles changed the RGB values slightly and left the decoded audio unchanged. These figures cover only the decoder process on a 128 GiB Mac.

Dimensions must be multiples of 16, at least 32 pixels per side, with at most 1280 × 720 pixels in total. The sample duration rounds up to the codec grid. Five seconds at 12.5 fps gives 65 frames, or 5.2 seconds. At 25 fps the decoder repeats the last frame once. Long or large clips also need room for the residual streams and attention tensors. Use `plan` to inspect the geometry before running.

`residual_bytes_without_text` is the size of one BF16 tensor holding all four residual streams for video and audio. Text, working buffers and the encoders require additional memory. `max_text_tokens` reports the remaining token budget for the selected clip, capped at 16,384.

## How it works

- The workflow follows the local CLI approach of [mmh3](https://github.com/mmh3-org/mmh3). A CPU process encodes prompt features with Qwen3.5-27B and optionally encodes one image with the Wan VAE. That process exits before sampling.
- Rust runs all transformer layers, including multimodal rotary embeddings, attention with sink logits, four residual streams, the expert router and joint video and audio updates. On Apple silicon with Metal 4 MPP, dense projections and grouped MoE experts run custom JIT `int8 × int8 -> int32` W4A8 matrix kernels with 1-pass Kronecker ConvRot256 + per-256-block INT8 quantisation, direct signed 4-bit register unpacking (no CPU XOR or BF16 scale/bias expansion), and a 256-thread GQA-8 lockstep INT8-QK / FP16-V Flash Attention kernel with fused attention sinks and per-head gating.
- Routed MoE shards are opened with `F_NOCACHE` and streamed by up to 8 parallel workers directly (`pread`) into a persistent zero-copy ring pool of shared `MTLBuffer`s (`RawSlotPool`). Fixed aligned expert windows (`dispatch_windows`) allow prefetching to start at the beginning of each layer in parallel with attention and dense projections, and 2,048-row activation bucketing keeps MLX's buffer cache reuse high across all 40 layers. `--experts-per-batch` defaults to 16 per head (`32` is recommended on 32 GiB+ Macs). Its packed byte count excludes activations and MLX buffers.
- Row-wise operations run in blocks of up to 2,048 tokens to limit temporary memory use. The sampler lets MLX reuse up to 4 GiB of idle buffers and clears the cache before decoding. Attention still spans the entire sequence. The Nix packages and shells set `MLX_ENABLE_TF32=0` to preserve FP32 projections on the M5. Keep that setting when running a raw Cargo binary.
- A separate process decodes the final latents with Turbo-VAED (CPU by default, or GPU via `--mps-decode`) and EAR VAE. FFmpeg writes H.264 and stereo AAC. No ComfyUI server is required.

For prepared inputs, `nix run .#magi2 -- sample --model "$models/MAGI-2-INT4-ConvRot" --input conditions.safetensors --out latents.safetensors` skips Python. Use the same clip options as the input. Both files use contiguous F32 tensors.

| Tensor | Shape | Files |
| --- | --- | --- |
| `video` | `[48, T, H/16, W/16]` | Input and output |
| `audio` | `[A, 64]` | Input and output |
| `text` | `[L, 5120]` | Input |
| `first_frame` | `[48, 1, H/16, W/16]` | Optional input |

`T` is the first element of `video_grid` in the plan and `A` is `audio_tokens`. The [bridge](tools/bridge.py) can prepare or decode files independently in the media shell.

## Verify formal proofs

```sh
nix build .#verify-routes --no-link
```

The optional Nix target checks **77 Verus proof obligations** (0 errors, `--no-cheating`, entire-crate verification) across four zero-overhead control-plane modules. The ordinary Rust build omits ghost proofs. No weights or GPU are needed for this check.

- [src/engine/routes.rs](src/engine/routes.rs) (**29 verified**): proves both `dispatch` and aligned-window `dispatch_windows` are lossless, stable-ordered, and batch-size invariant over the restore index.
- [src/engine/tiles.rs](src/engine/tiles.rs) (**28 verified**): proves `plan_tiles` partitions sorted expert routes into contiguous, disjoint, same-expert tiles covering `0..local.len()`, and proves the `BAND=8` dense Metal GEMM swizzle is a total bijection.
- [src/engine/nibble.rs](src/engine/nibble.rs) (**7 verified**): Z3 `bit_vector` proof over all $2^{32} \times 8$ inputs that direct two's-complement 4-bit register unpacking matches legacy `(word ^ 0x8888_8888) - 8`.
- [src/engine/io_plan.rs](src/engine/io_plan.rs) (**13 verified**): proves `ReadWorkers::take_slot`, `plan_readers`, overflow-free `fits_ram_budget`, boundary-safe `can_skip_step` (steps `0, 1, N-2, N-1` and `threshold == 0` never skip), `SlotState` Worker/GPU exclusivity, `pool_capacity`, and non-truncating `bucket_rows`.

The proofs cover CPU control-plane invariants and arithmetic equivalences. Kernel precision, numerical agreement across quantised paths and video quality are checked separately by `magi2 verify` and end-to-end runs.

## Develop

```sh
direnv allow
nix fmt
nix flake check
nix develop --command cargo test --release --locked
nix develop .#media --command cargo run --release --locked -- verify
```

The default development shell provides the Rust toolchain, CMake, formatting and repository hooks. The media shell adds the environment for the Python tools. GPU tests run separately with `cargo test --release --locked -- --ignored --test-threads=1`. On Unix hosts without Metal, `cargo test --locked --no-default-features` exercises the planner and shard reader.

The numerical reference uses the pinned backend's original CPU streaming implementation. The native sampler, file reader, process orchestration and verification fixtures live in this repository. See [Sand AI's implementation](https://github.com/SandAI-org/MAGI-2/tree/bb7cae9e853ea0e598c585470ec6cc4bbeffaffe) for the original architecture and [the wrapper notices](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper/blob/4ce06d8a6962b66ae15bd92aca74572e2e00354a/THIRD_PARTY_LICENSES.md) for component credits.
