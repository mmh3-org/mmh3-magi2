# mmh3-magi2

An experimental Rust harness for [Sand AI MAGI-2](https://github.com/SandAI-org/MAGI-2) on Apple silicon. It streams the [full INT4 ConvRot checkpoint](https://huggingface.co/mesmertech/MAGI-2-INT4-ConvRot/tree/8896fed3ef8ee20b12bc317a4283e4247e6931da) from local storage and samples video and audio together on Metal.

The default path uses 16 Euler steps, signed INT4 weights, BF16 activations and CPU prompt encoding and decoding. It keeps the same schedule, resolution and audio generation as the original harness. The specialised M5 Max kernels preserve the order of rounding at the points where a small change can send a token to different experts.

## Measurements

We tested an M5 Max with 128 GiB of unified memory and an internal SSD. The minimum system memory needed to generate a clip is unknown. MLX peaks exclude the prompt encoder, decoder, file cache and other processes.

| Workload | Configuration | Active time | Comparison |
| --- | --- | ---: | --- |
| 896 × 512, 41 frames, 16 steps, stereo AAC | Original harness `fe0f153` | 64 min 13 s | Reference MP4 |
| Same clip and seed | Earlier streamed implementation | 51 min 24 s | Identical latents and MP4 |
| One 40-layer pass on the same prepared input | Original MLX projections | 146.28 s | Reference video and audio tensors |
| Same pass | Specialised Metal kernels with fused routing, 16 experts per batch | 88.70 s | Identical output file, 4.36 GiB peak MLX allocation |
| 41-frame latents to MP4, 512-pixel tiles | CPU video and audio | 200.08 s | Reference MP4 |
| Same latents and tile size | Metal convolutions, CPU normalisation and audio | 23.94 s | Byte-identical MP4 |
| Same latents and tile size | Metal decoder windows, CPU audio | 19.10 s | Byte-identical MP4 |

Active time includes work from launch to output for whole clips. The one-pass tests omit text encoding and decoding. The last three rows include the audio decoder and FFmpeg. They reuse the same saved latents and omit sampling. The Mac was shared. Times exclude time paused for other jobs, and runs made at different times can differ in cache state and memory pressure. These are individual observations. Equality is for the measured inputs and software versions.

### Comparing samplers at 12.5 and 25 fps

We generated each clip twice on the same 128 GiB M5 Max running macOS 27.3.1. Each pair used the same executable. Only the control added `--mlx-experts`. Both paths used the full signed INT4 checkpoint on the internal SSD, 896 × 512, seed 42, 16 Euler steps, 16 experts per batch, `--metal-text` and `--metal-decode`. For both skipping-rope pairs we used the same [`jumprope_jp` prompt](https://github.com/hibalos/magi2-single-gpu-bench/blob/53767173c17e93c2914e68997866d469deec9310/prompts/benchmark_prompts.json).

| Scene | Revision | Frames | Frame rate | Original MLX sampler | Specialised sampler | Peak MLX allocation, specialised |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Skipping rope | `10aa070` | 65 | 12.5 fps | 42 min 59.119 s | 25 min 20.783 s | 7.80 GiB |
| Harbour portrait | `c1ea464` | 65 | 12.5 fps | 43 min 38.602 s | 24 min 37.480 s | 7.08 GiB |
| Skipping rope | `c1ea464` | 130 | 25 fps | 102 min 52.216 s | 60 min 57.332 s | 12.04 GiB |

Times in the table cover launch through MP4 creation and process exit. They exclude queueing. No run in this table paused. Each timing is a single observation. External GPU activity varied, so these measurements cannot isolate the effect of a particular kernel.

At 25 fps, we excluded step 1 because it includes initialisation and steps 6 and 16 because GPU counters reset during the MLX run. The specialised sampler was faster in all 13 remaining pairs, taking 2,951.547 s against 4,977.320 s in total (40.7% less time). This comparison covers the selected denoising steps only. The largest combined process footprint sampled during the specialised run was 21.98 GiB. Brief peaks between samples can be higher.

For each row, we compared the prompt embeddings, video and audio latents, every decoded RGB frame, all 229,320 stereo sample pairs and the MP4 itself. Every comparison within a row matched byte for byte. The eyes still blur during fast jumps, and motion slows near the end. In the harbour scene, a patch of mist passes over the collar. At 25 fps the harness holds the final frame for one extra frame interval.

### Earlier five-second runs at 12.5 fps

We timed the CLI from launch to exit while generating a clip of a woman skipping rope. We requested five seconds at 896 × 512 and 12.5 fps. The output contains 65 frames (5.20 s) and 44.1 kHz stereo AAC. Every run used the same [`jumprope_jp` prompt](https://github.com/hibalos/magi2-single-gpu-bench/blob/53767173c17e93c2914e68997866d469deec9310/prompts/benchmark_prompts.json), seed 42, signed INT4 weights on the internal SSD, BF16 activations, 16 Euler steps, 16 experts per batch, `--metal-text` and `--metal-decode`.

| Uninterrupted run | Input preparation | Sampling | Decoding through exit | Total |
| --- | ---: | ---: | ---: | ---: |
| Before expert buffer reuse and attention sharing | 24.2 s | 39 min 49.9 s | 25.4 s | 40 min 39.565 s |
| With both changes (`c1e37ea`) | 18.4 s | 33 min 58.2 s | 26.3 s | 34 min 42.928 s |
| With the three-stage expert kernel | 15.9 s | 26 min 39.2 s | 25.3 s | 27 min 20.362 s |
| Plus the fused QKV projection | 14.6 s | 26 min 5.4 s | 23.0 s | 26 min 42.998 s |
| Plus paired attention maxima and fused feed-forward projections | 14.8 s | 26 min 44.4 s | 23.2 s | 27 min 22.411 s |

The totals exclude time waiting to launch. File timestamps give approximate stage times. The last run took 39.413 s longer than the previous one. This comparison does not establish an end-to-end benefit from the last two changes. The sampler reported a peak of 8.12 GiB in MLX allocations in each run. The prompt embeddings, video and audio latents and MP4 files matched byte for byte across the table and with the CPU text encoder and decoder control. A separate run using `--mlx-experts` for the original sampler maths produced exactly the same files. These checks cover the tested input and build settings. Fast jumps softened the eyes and the last three frames showed little movement in all versions.

We also rendered a woman on a train with the last build in the table. Only the prompt changed. The run took 25 min 15.298 s without interruptions. The prompt embeddings, video and audio latents, all 65 decoded frames, 229,320 stereo sample pairs and the MP4 matched the earlier Metal implementation for that scene.

The Mac was shared and the run times varied even in unchanged layers. To compare the first two builds, we ran the same prepared input through 40 layers with each build twice, reversing the order for the second pair. The earlier build took 124.706 s and 134.683 s. The newer build took 126.145 s and 132.584 s. The mean difference was only 0.33 s and the faster build changed with the order. All four output files matched.

The older 17-minute result at 640 × 352 used a different workload with INT8 activations, ten steps, residual reuse and GPU video decoding. In a separate 896 × 512 comparison on the same seed those settings gave SSIM 0.8724 and PSNR 25.07 dB against the 16-step reference. Keep them off for fidelity comparisons.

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
models="$HOME/.cache/magi2-metal/models"
nix run . -- weights --models "$models" --i2v
```

This queries Hugging Face metadata, checks existing file sizes and reports free space on the target volume. The tested text-to-video setup occupied 301.46 GB with the BF16 Qwen encoder. Adding the first-frame encoder brings the total to about 304 GB. Allow additional space for downloads, outputs and system use. The 41 transformer shards alone contain 244,853,249,152 bytes of tensor data. Reading every weight once per step would move about 3.92 TB across 16 steps. This is a read budget. Actual disk traffic depends on routing and file caching.

Only add `--download` to fetch weights. Omit `--i2v` if you only want text-to-video. You can reuse an existing directory created by the pinned wrapper's INT4 downloader.

```sh
nix run . -- weights --models "$models" --i2v --download
nix run .#magi2 -- check --model "$models/MAGI-2-INT4-ConvRot"
nix run . -- verify --expert-shard "$models/MAGI-2-INT4-ConvRot/model-00004-of-00041.safetensors"
```

`check` validates the index, shard lengths, tensor ranges, shapes, dtypes and quantisation metadata without reading the full payload. It does not verify checksums. The optional expert check reads the first expert's gate, up and down projections in layer 2 and compares them with PyTorch.

### Alternative checkpoint

The [W4A8 ConvRot checkpoint](https://huggingface.co/mesmertech/MAGI-2-W4A8-ConvRot/tree/5ea800990cb60b6bdf08a1cc670e2c250e18d9a3) uses 16 reconstruction levels with E4M3 relative scales. Its transformer alone is about 275 GB. Plan with `nix run . -- weights --encoding codebook --models "$models"`, then add `--download` to fetch it. Use `--encoding codebook` with `plan` and `generate`. The checkpoint lives in `$models/MAGI-2-W4A8-ConvRot`. The native `check` and `sample` commands detect the encoding from the model.

The routed kernel reconstructs signed INT8 levels once per weight window. It multiplies them by FP32 channel scales and rounds to BF16 inside the matrix product. Activations stay in BF16. Other projections expand to BF16 on the GPU. We checked real expert weights and a single routed layer, plus a synthetic model. A complete video from this checkpoint remains untested. Codebook weights require streaming and reject `--w4a8` and `--ram-cache-layers` above zero.

## Generate a clip

```sh
printf '%s\n' 'A red paper boat drifts across a quiet pond. Soft rain falls.' > prompt.txt
nix run . -- generate --models "$models" --prompt-file prompt.txt \
  --width 640 --height 352 --seconds 5 --fps 12.5 --steps 16 \
  --seed 42 --out boat.mp4
```

On the tested M5 Max, this runs the full 16-step schedule at the comparison resolution. A five-second request yields 65 frames at 12.5 fps (5.2 seconds). The two Metal switches accelerate prompt encoding and video decoding.

```sh
nix run . -- generate --models "$models" --prompt-file prompt.txt \
  --width 896 --height 512 --seconds 5 --fps 12.5 --steps 16 \
  --metal-text --metal-decode --seed 42 --out boat-896.mp4
```

For the same 5.20 s of output at 25 fps, use `--seconds 5.2 --fps 25` and a different output filename. That produces 130 frames including the final hold. With `--seconds 5 --fps 25` the decoder grid gives 126 frames (5.04 s).

### Compare speed and fidelity

Keep the same prompt bytes, seed, dimensions, frame rate, expert batch size and decoder settings. Start with the defaults. To compare the original sampler maths on the same weights, add `--mlx-experts`. This selects MLX `gather_qmm` for signed weights or `gather_mm` for codebook weights, together with the original normalisation, residual updates and attention layout. Use distinct output paths.

| Option | What changes |
| --- | --- |
| `--ram-cache-layers N` | Retain dense weights and the first N routed layers across steps. Each routed layer costs about 6 GiB in addition to the dense cache. Swapping can outweigh any saving in reads. |
| `--experts-per-batch N` | Change the number of experts read together, from 1 to 256. This can change which MLX projection is used on a partial batch. |
| `--w4a8` | Use the signed checkpoint with INT8 activations in eligible projections and attention. This can change routing. |
| `--fast` | Use the [ten-step schedule](https://github.com/hibalos/magi2-single-gpu-bench#readme) with Euler updates for video and variable-step Adams–Bashforth for intermediate audio updates. Omit `--fast` to set `--steps N` and use the original Euler schedule. |
| `--step-cache 0.22` | Reuse the middle 36-layer residual when the accumulated change in outer blocks is small. The default threshold is zero. |
| `--metal-text` | Run the large BF16 Qwen3.5-27B projections and four-tap causal convolutions on Metal in the pinned arm64 reduction order. Keep the remaining text operations on the CPU. Incompatible with `--mps-text`. |
| `--mps-text` | Encode the prompt on the Apple GPU. Text features can change. |
| `--metal-decode` | Keep Turbo-VAED windows on Metal for FP32 convolutions, normalisation, activations and residuals. Match the pinned arm64 accumulation order. Tiling and audio stay on the CPU. Mutually exclusive with `--mps-decode`. |
| `--mps-decode` | Decode the full video network on the Apple GPU. Pixels can change. Audio stays on the CPU. |

For example, to reproduce the settings of the earlier short run, use the following command. Expect differences in motion, fine detail and audio.

```sh
nix run . -- generate --models "$models" --prompt-file prompt.txt \
  --width 640 --height 352 --seconds 5 --fps 12.5 --fast --w4a8 \
  --step-cache 0.22 --experts-per-batch 32 --mps-decode \
  --seed 42 --out boat-fast.mp4
```

Add `--image frame.png` for first-frame conditioning. Use a PNG or JPEG. The output directory must exist. The CLI refuses to overwrite an output and publishes the MP4 only after decoding succeeds.

Use `--tile-size 128` to reduce decoder memory. The default is 512 pixels. The decoder accepts zero for full frames or multiples of 16 starting at 32. In a test on the same 41-frame latents at 896 × 512, peak decoder footprint fell from 43.54 GiB to 6.65 GiB at 128 pixels. Smaller tiles changed the RGB values slightly and left the decoded audio unchanged. These figures cover only the decoder process on a 128 GiB Mac.

Dimensions must be multiples of 16, at least 32 pixels per side, with at most 1280 × 720 pixels in total. The sample duration rounds up to the codec grid. Five seconds at 12.5 fps gives 65 frames, or 5.2 seconds. At 25 fps the decoder repeats the last frame once. Long or large clips also need room for the residual streams and attention tensors. Use `plan` to inspect the geometry before running.

`residual_bytes_without_text` is the size of one BF16 tensor holding all four residual streams for video and audio. Text, working buffers and the encoders require additional memory. `max_text_tokens` reports the remaining token budget for the selected clip, capped at 16,384.

### Experimental Preview Refiner

The optional `generate --refine` mode requires three [Preview](https://github.com/SandAI-org/MAGI-2-preview/tree/f68a0f9bbccbea56e0177a9bd912abc3b18ffe61) Refiner shards under `$models/MAGI-2-preview/refiner`. The base downloader does not fetch them. The base pass uses 12.5 fps at roughly half the target dimensions, aligned to the codec grid. The Refiner uses five FlowUniPC steps, local 3D attention and `2T − 1` latent frames. It preserves the base audio. `--refine-cfg 1` omits the negative pass.

A five-second request starts with 17 latent frames and refines to 33. At 25 fps the decoder holds the last frame for a total of 130 frames. At 12.5 fps it keeps every other frame for 65 frames. Both outputs last 5.2 seconds. The standalone `refine` command accepts saved latents and prompt features. Its `--latent-frames` option overrides the temporal grid.

This combination of the original base model and Preview Refiner is experimental. Tests with a person jumping rope showed blurred faces and duplicate ropes even with the full temporal grid. Use the native resolution for visual comparisons.

## How it works

With `--metal-text`, safetensors reads the seven large Qwen projection shapes directly into shared Metal buffers. For 64 to 512 input tokens the encoder packs every 32nd feature together, computes eight FP32 partial results per output element and reduces them in the pinned arm64 order. Other lengths use direct dot products. A separate kernel handles the four-tap convolution in the 47 linear attention layers. The pinned CPU fallback would launch a convolution for each of the 10,240 channels.

We timed the 62-layer encoder with the same 330-token prompt, including its template. Two runs of the previous Metal projections with CPU convolution took 22.41 s and 20.80 s. The two runs between them took 17.34 s and 12.11 s with the new kernels. Memory pressure varied on this shared Mac. All four runs matched the CPU reference bit for bit across 267 × 5,120 BF16 values. The timing starts with token IDs and ends with features on the CPU. It excludes process start-up, tokenisation, sampling and decoding.

- The [mmh3](https://github.com/mmh3-org/mmh3) style CLI prepares the prompt with Qwen3.5-27B and optionally encodes the first frame with the Wan VAE. This process exits before sampling.
- Rust runs 40 joint video and audio transformer layers. Attention uses 64 query heads, eight key/value heads, rotary positions and sink logits. Each routed layer selects eight out of 256 experts for each of 16 router heads.
- The Metal sampler reads expert windows into shared buffers. Up to eight readers fill slots in parallel. The GPU consumes windows in order before the readers may reuse the slots.
- On macOS the sampler requests `F_NOCACHE` for streamed weights. The readers match file and buffer offsets within a 16 KiB page and read partial pages separately. Shared slots use 32-bit words for both packed weights and relative scales. The `--mlx-experts` reader can align relative scales at any byte offset. A packed word at a non-word file offset falls back to an ordinary read. The MLX reader reserves up to 16,383 extra bytes per array and excludes the prefix from conversion and upload.
- The [M5 expert kernel](src/engine/kernels/expert.rs) runs the gate and up projections, gated activation, rotation and down projection in one dispatch. Sixteen SIMD groups handle up to 32 rows together. They work through 2,048 hidden channels in eight bands of 256, keeping both BF16 intermediate matrices in 32 KiB of threadgroup memory. The down projection accumulates in FP32 across the bands and rounds once to BF16. The signed path rounds each channel scale to BF16 before multiplying. The codebook path keeps the FP32 scale until after multiplication.
- Each signed expert projection reads two consecutive 16-channel weight fragments together. A byte mask moves the signed nibbles into the upper four bits. Dividing by 16 in FP16 recovers each small integer exactly before the original FP32 multiplication and BF16 rounding.
- The fused expert kernel looks up the gate coefficient using the 16 bits of the rounded BF16 gate. It builds the 256 KiB FP32 table on the GPU once per sampling thread. The clamp and final product use the same rounding points as the direct activation.
- In the first 128 terms of the rotation, columns 64 apart within a 128-column block agree up to sign. The kernel shares that partial sum and finishes each column separately, saving a quarter of the products in the rotation. The low four bits of the positions select one of 32 fixed sign patterns, one per SIMD lane. A 512-byte constant table holds these patterns. The remaining bits determine which panels change sign. It converts exact negative zero to positive zero before rounding.
- Matrix batches of at least 512 rows round the output storage up to a multiple of 512 for reuse across experts. One extra threadgroup clears any padding. Only live rows reach the mixer. Short signed batches that originally used MLX vector reductions still use them, even if a weight window splits a batch.
- With signed INT4 QKV weights, the [M5 QKV kernel](src/engine/kernels/qkv.rs) projects 32 rows and one 128-channel head per threadgroup. It rounds to BF16, applies RMS normalisation and rotary embeddings to Q and K, and writes the K/V blocks that attention reads. At 30,955 tokens this avoids a 604.6 MiB intermediate. The first and last two layers use separate weights for video, audio and text. The kernel selects the weights from the first row of each tile, so the video and audio lengths must both be positive multiples of 32. Any other split uses the earlier path. Inputs below 13 rows in a group keep the pinned MLX vector reduction. Above 524,287 rows the harness uses the earlier projections to keep the packed offsets in range. The original sampler, codebook QKV weights and W4A8 use their existing paths.
- The attention output projects 8,192 channels into 6,144 with signed INT4 weights. The specialised kernel handles 33 to 262,143 rows. The outer layers project the three groups separately when each group has at least 33 rows and the total stays within that limit. MLX can split the reduction at 32 rows or fewer, so those inputs keep the original calculation. Other encodings and the original sampler also keep their previous paths.
- The [feed-forward kernels](src/engine/kernels/mlp.rs) split the input directly into 16 expert heads and compute the two gated branches in the same dispatch. After routing, the rotation reads from the heads directly. The three output projections share one dispatch and keep the original BF16 rounding points when adding the results. Each 32-row tile uses weights from one modality. The two gated branches stay live while the experts run. Together they occupy 241.84 MiB at 30,955 rows.
- This path requires streamed signed INT4 weights. MLX changes its reduction for short blocks. If the final 2,048-row block contains fewer than 65 rows in video, audio, text or the full sequence, the harness keeps the earlier projections. The same fallback applies when the combined sequence exceeds 262,143 rows.
- The four outer layers use two signed INT4 projections. The first computes the gate and up branches together, applies SwiGLU with the original BF16 rounding and writes 16,384 channels. The second projects the rotated result back to 6,144 channels. Groups of up to 32,768 rows run in one pass per projection. Larger groups retain 2,048-row chunks. If the last chunk of any group contains fewer than 33 rows, all three groups keep the earlier implementation to preserve the MLX reduction.
- The M5 kernels combine full attention with its output gate for 64 query heads of width 128 sharing eight key and value heads. They pack the keys and values once per layer into 32-row blocks shared by eight query heads. Four SIMD groups cover 64 query rows of one head and read each 32-row block together into 16 KiB of threadgroup memory. The two device buffers together use 121 MiB for 30,955 tokens. For full blocks the kernel loads K and V into registers before the reuse barrier and finds two row maxima before applying the positive score scale. Both the sink and the block maximum use the same finite lower bound after scaling. Padding has a score of negative infinity, so it contributes no probability even at that lower bound. Each block keeps the attention sinks, sums the denominator in groups of 16 keys and multiplies 32 values at a time. The result rounds to BF16 before the gate. When a routing head produces 16 output buffers, the mixer reads those buffers directly using the original restore indices.
- The stream and gate projections use the pinned MLX FP32 reduction order. For each block of up to 2,048 rows they preserve the split along the input dimension and send a one-row remainder back to MLX. The kernels depend on the M5 SIMD matrix layout and on `MLX_ENABLE_TF32=0`, set by both Nix packages and the development shell.
- The signed sampler normalises the four-stream mix before writing the 6,144-channel branch. The update writes the four streams and computes the next projection's RMS gain at the same time. Both reductions use the rounded BF16 values. Each of the 512 threads keeps two partial sums to preserve MLX's 1,024-thread order. A step-cache hit replaces the streams and discards the gain.
- Residual streams and rotary normalisation use FP32 intermediates. Row blocks limit temporary memory and attention spans the full sequence. The decoder runs Turbo-VAED and EAR VAE in a separate process. The Metal decoder reads the twofold nearest-neighbour upsample directly inside the spatial convolution. It preserves the CPU order of FP32 multiply-adds. FFmpeg writes H.264 and stereo AAC.

We compared individual changes on a 30,955-token denoising step. Each of four passes timed both versions on identical inputs at each layer. We reversed the order between passes. Each time is the mean of four sums over the indicated layers. All output words matched in every comparison, as did the final latent files.

| Timed operation | Earlier version | New version | Time saved |
| --- | ---: | ---: | ---: |
| 36 whole routed layers with the three-stage expert kernel | 103.069 s | 98.054 s | 4.87% |
| 36 fused QKV projections, normalisation and packing | 4.521 s | 3.855 s | 14.73% |
| 40 attention calls from packed Q/K/V through gating with paired maxima and K/V preloading | 34.770 s | 34.118 s | 1.88% |
| Feed-forward projections in 36 routed layers, including weight reads and excluding the common expert computation | 15.481 s | 12.515 s | 19.16% |

The first row includes projection and attention. We timed the other operations separately. The feed-forward projections finished sooner in 143 of 144 comparisons. All 824,145,920 BF16 values checked at each layer matched. QKV took 5.87% less time with separate kernels first and 23.14% less with fusion first. The timings overlap and cannot be added.

In four further passes we timed the same feed-forward change over the entire routed layer, including attention, weight reads and expert computation. Mean time for the 36 layers fell from 88.181 s to 86.846 s (1.51%). The fused path finished sooner in 106 of 144 pairs. It saved 3.09% when it ran first and took 0.08% longer when it ran second. The paired runs therefore give a less certain estimate at layer level. All outputs matched.

In two separate pairs of complete sampler processes, fusing QKV took 1.94% longer in one order and 5.73% less in the reverse order. The four unchanged outer layers moved in the same direction as the 36 routed layers in each pair. The whole-step effect remains uncertain.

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

The optional Nix target verified 165 obligations across five Rust modules with zero errors. It uses `--no-cheating` and checks each entire crate. No weights or GPU are required. Ordinary Rust builds omit the proof code.

| Module | Verified | Properties |
| --- | ---: | --- |
| [routes](src/engine/routes.rs) | 29 | Both routing plans preserve every row and its restore index regardless of batch size. |
| [tiles](src/engine/tiles.rs) | 91 | Residual tiles preserve the RMS input order and select the correct group. Dense QKV tiles use one group throughout. Outer feed-forward tiles stay within the matrix and the final chunk preserves the reduction. Expert tiles cover every row once. The rotation signs factor by fragment. The lane table and panel sign changes recover the required signs, and the accumulator identities hold over mathematical integers. Paired columns share the first 128 signs up to a common flip. Each 32 × 256 tile maps uniquely to packed SIMD fragments. Both shared banks use this layout. The down projection covers every output column once. Paired reads stay inside the gate, up and down weight planes. The dense kernel's band permutation is a bijection. The QKV projection covers the shared tile exactly once and writes each K/V fragment in the order attention reads it. The feed-forward grid fits in range, the input tile for each modality is unique and the last block stays on the single matrix reduction. The attention output projection stays within the dispatch and buffer limits and uses one reduction partition. For a full attention block, deterministic nearest rounding preserves a winning score. Applying the lower bound after scaling preserves a larger sink. The packed attention layout covers each 32 × 128 block exactly once. The four SIMD groups cover each live query row once and read within the padded buffers. Each packed fragment in a shared tile has a unique writer. The projection sizes meet the split conditions and the four comparisons recover the original buffer and row from ordered offsets. |
| [nibble](src/engine/nibble.rs) | 15 | For every 32-bit word and all eight positions, the signed byte shifts, the four-lane halfword unpack and the masked high nibbles agree with affine decoding. Each validated E4M3 scale and unsigned nibble select the intended row and column inside the codebook. |
| [io_plan](src/engine/io_plan.rs) | 25 | File and buffer page offsets, word alignment, read boundaries, allocation limits including alignment padding, reader capacity, slot ownership states, RAM budget arithmetic, cache boundaries, row rounding and the final projection chunk follow their specifications. Each four-value padding cell maps to exactly one writer. |
| [refiner_grid](src/engine/refiner_grid.rs) | 5 | Checked voxel counts respect the size limit and a successful inverse restores the input permutation. |

The attention maximum proof uses common fixed-point units for the exact scaled scores and their nearest rounded values. It assumes positive scaling and a valid maximum index. Infinities retain their order and NaNs are excluded. A Metal test checks negative dot product overflow against MLX on full and partial blocks. If converting the finite sink to base two also overflows towards negative infinity, pinned MLX can return NaNs. In that synthetic case the packed kernel preserves the sink and returns zero when every key has a score of negative infinity. The test also checks recovery when a later key has a finite score.

The expert projection rule assumes the pinned MLX implementation and at most 256 experts per head. For example, a full chunk of 8,192 rows takes the matrix path. A short final chunk can take a vector path with different rounding. The proof checks the selection arithmetic. The behaviour of actual worker threads, GPU execution, floating-point results and video quality require separate tests.

## Develop

```sh
direnv allow
nix fmt
nix flake check
nix develop --command cargo test --release --locked
nix develop .#media --command cargo run --release --locked -- verify
```

The default development shell provides the Rust toolchain, CMake, formatting and repository hooks. The media shell adds the environment for the Python tools. GPU tests run separately with `cargo test --release --locked -- --ignored --test-threads=1`. On Unix hosts without Metal, `cargo test --locked --no-default-features` exercises the planner and shard reader.

The local Metal tests compare all seven supported Qwen projection shapes, the linear attention convolution and the Turbo-VAED decoder with the pinned CPU implementation. They cover partial tiles, temporal boundaries and widths that leave a partial group of four pixels. They also compare the FP32 values from overlapping decoder windows before conversion to pixels.

The large 3D convolutions use 64 output channels and 16 pixels per SIMD group. Normalisation follows the two levels of 16 partial sums used by the pinned PyTorch build. The decoder uses the CPU for spatial planes that leave an incomplete group of 32 positions and for the scalar ReLU and SiLU tails of each CPU task. A different PyTorch build or CPU thread count can change the reference rounding. Metal matrix accumulation order and the layout of SIMD matrix fragments can also differ between Apple GPU generations. The Qwen projection kernel uses the layout tested on M5.

```sh
nix develop .#media --command sh -c 'MAGI2_TEST_METAL=1 "$MAGI2_PYTHON" -B tools/test_bridge.py'
```

The numerical reference uses the pinned backend's original CPU streaming implementation. The native sampler, file reader, process orchestration and verification fixtures live in this repository. See [Sand AI's implementation](https://github.com/SandAI-org/MAGI-2/tree/bb7cae9e853ea0e598c585470ec6cc4bbeffaffe) for the original architecture and [the wrapper notices](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper/blob/4ce06d8a6962b66ae15bd92aca74572e2e00354a/THIRD_PARTY_LICENSES.md) for component credits.
