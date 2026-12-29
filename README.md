# mmh3-magi2

An experimental Rust harness for [Sand AI MAGI-2](https://github.com/SandAI-org/MAGI-2) on Apple silicon. It streams the [full INT4 ConvRot checkpoint](https://huggingface.co/mesmertech/MAGI-2-INT4-ConvRot/tree/8896fed3ef8ee20b12bc317a4283e4247e6931da) from local storage and samples video and audio together on Metal.

**Status** — Tested on an M5 Max against a three-layer PyTorch reference and one real routed expert. Both MP4 paths have also run through all 40 layers using synthetic weights. A full generation with the trained model is still unverified. Its minimum memory requirement, speed and output quality on a Mac are unknown.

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

The lightweight `magi2` package contains the native CLI. The default package also supplies the pinned Python environment, the [reference backend](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper/tree/4ce06d8a6962b66ae15bd92aca74572e2e00354a) and FFmpeg. After Nix setup, `verify` runs offline. It creates a temporary checkpoint and compares two Euler steps with the CPU reference for both text and first-frame conditioning at expert batch sizes 1, 3 and 8. It checks relative L2 error on the update from the initial noise and requires the supplied first frame to remain unchanged.

`--pipeline` also checks a 40-layer step against analytically derived video and audio latents. It then runs `generate` twice at 32 × 32 pixels with a single step and synthetic encoders, transformer and decoders. It decodes both MP4s and checks the video frame counts and the length of the stereo audio. It needs a temporary directory on a volume that supports sparse files, such as APFS. The temporary shards have the full model's logical dimensions and use very little physical storage. Their timings and memory use do not predict performance with trained weights.

## Plan storage before downloading

```sh
models=/Volumes/fast-ssd/magi2
nix run . -- weights --models "$models" --i2v
```

This queries Hugging Face metadata, checks existing file sizes and reports free space on the target volume. The full setup is about 304 GB with the BF16 Qwen encoder. Allow additional space for downloads, outputs and system use. The 41 transformer shards alone contain 244,853,249,152 bytes of tensor data. Reading every weight once per step would move about 3.92 TB across 16 steps. This is a read budget. Actual disk traffic depends on routing and file caching.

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

Add `--image frame.png` for first-frame conditioning. Use a PNG or JPEG. The output directory must exist. The CLI refuses to overwrite an output and publishes the MP4 only after decoding succeeds.

Use `--tile-size 128` to reduce decoder memory. The default is 512 pixels. The decoder accepts zero for full frames or multiples of 16 starting at 32. In a test on the same 41-frame latents at 896 × 512, peak decoder footprint fell from 43.54 GiB to 6.65 GiB at 128 pixels. Smaller tiles changed the RGB values slightly and left the decoded audio unchanged. These figures cover only the decoder process on a 128 GiB Mac.

Dimensions must be multiples of 16, at least 32 pixels per side, with at most 1280 × 720 pixels in total. The sample duration rounds up to the codec grid. Five seconds at 12.5 fps gives 65 frames, or 5.2 seconds. At 25 fps the decoder repeats the last frame once. Long or large clips also need room for the residual streams and attention tensors. Use `plan` to inspect the geometry before running.

`residual_bytes_without_text` is the size of one BF16 tensor holding all four residual streams for video and audio. Text, working buffers and the encoders require additional memory. `max_text_tokens` reports the remaining token budget for the selected clip, capped at 16,384.

## How it works

- The workflow follows the local CLI approach of [mmh3](https://github.com/mmh3-org/mmh3). A CPU process encodes prompt features with Qwen3.5-27B and optionally encodes one image with the Wan VAE. That process exits before sampling.
- Rust runs all transformer layers, including multimodal rotary embeddings, attention with sink logits, four residual streams, the expert router and joint video and audio updates. MLX evaluates INT4 projections directly. Fusing the gated activation and four-stream mixing avoids writing their FP32 intermediate results to memory between operations. A single reader fetches and converts the packed rows of the next expert group while Metal runs the current group. The reader skips unused experts. A bounded queue holds one group and MLX queues at most three output tiles. `--experts-per-batch` defaults to 16 per head. Its packed byte count excludes activations, converted scales and MLX buffers.
- Row-wise operations run in blocks of up to 2,048 tokens to limit temporary memory use. The sampler lets MLX reuse up to 4 GiB of idle buffers and clears the cache before decoding. Attention still spans the entire sequence. The Nix packages and shells set `MLX_ENABLE_TF32=0` to preserve FP32 projections on the M5. Keep that setting when running a raw Cargo binary.
- A separate CPU process decodes the final latents with Turbo-VAED and EAR VAE. FFmpeg writes H.264 and stereo AAC. No ComfyUI server is required.

For prepared inputs, `nix run .#magi2 -- sample --model "$models/MAGI-2-INT4-ConvRot" --input conditions.safetensors --out latents.safetensors` skips Python. Use the same clip options as the input. Both files use contiguous F32 tensors.

| Tensor | Shape | Files |
| --- | --- | --- |
| `video` | `[48, T, H/16, W/16]` | Input and output |
| `audio` | `[A, 64]` | Input and output |
| `text` | `[L, 5120]` | Input |
| `first_frame` | `[48, 1, H/16, W/16]` | Optional input |

`T` is the first element of `video_grid` in the plan and `A` is `audio_tokens`. The [bridge](tools/bridge.py) can prepare or decode files independently in the media shell.

## Verify expert routing

```sh
nix build .#verify-routes --no-link
```

The optional Nix target checks [the Rust dispatcher](src/engine/routes.rs) with Verus. The ordinary Rust build omits the proofs. No weights or GPU are needed for this check.

Each router choice has a distinct position, even if several choices belong to the same token. The dispatcher groups the choices by expert. [The round-trip theorem](src/engine/routes/round_trip.rs) proves that every packed row is used once and maps back to the original token and expert. Given the same choices, changing the batch size preserves the entire restore index. For example, a router that chooses experts `[2, 0, 1, 2]` packs the four rows in order `[1, 2, 0, 3]`. The index `[2, 0, 1, 3]` recovers the original order, including both choices of expert 2.

The proof covers the CPU index calculation for positive batch sizes and top-k values with valid expert IDs and 32-bit row indices. It assumes allocations succeed. The GPU must preserve row order when it processes and concatenates the groups. Kernel precision, numerical agreement between different batch sizes and video quality still require separate measurements.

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
