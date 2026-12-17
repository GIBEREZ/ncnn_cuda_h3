# MiniMax-H3 CUDA usage

[Build the application](README.md#build-from-source) before running these PowerShell examples from the repository root. Quote each resolution so PowerShell passes it as a single argument. Set `CUDA_VISIBLE_DEVICES` before launch to select a physical GPU. The program uses logical device 0.

[Model files](#model-files) · [INT4](#int4-weights) · [Examples](#generate-a-video) · [LoRA](#lora) · [Memory](#memory-planning) · [Options](#command-line-options)

## Model files

Download the ncnn export from [Hugging Face](https://huggingface.co/nihui-szyl/h3-ncnn/tree/main/h3) or [ModelScope](https://www.modelscope.cn/models/nihuisyzl/h3-ncnn). Keep the license and notices with the files. The examples below use the Hugging Face CLI. If the files are already installed, select their directory with `-m`.

### BF16 text to video

Allow about 128 GB for text-to-video with stereo audio. This subset includes a precomputed modulation bank for the default 50-point schedule. Keep the `fixed-build` files for other schedules.

```powershell
hf download nihui-szyl/h3-ncnn --local-dir model `
    --include 'h3/LICENSE' 'h3/NOTICE' 'h3/processor/*' 'h3/text_encoder/*' `
    'h3/vae/decoder.ncnn.*' 'h3/audio_vae/decoder.ncnn.*' `
    'h3/transformer/fl2va/transformer-core.ncnn.*' `
    'h3/transformer/fl2va/fixed-build/modulations.ncnn.*' `
    'h3/transformer/fl2va/fixed-modulations-bf16-steps50-none.bin'
```

### Keyframes and references

For image keyframes, add the vision encoder, spatial VAE encoder and matching modulation bank.

```powershell
hf download nihui-szyl/h3-ncnn --local-dir model `
    --include 'h3/vision/*' 'h3/vae/encoder_spatial.ncnn.*' `
    'h3/transformer/fl2va/fixed-modulations-bf16-steps50-video.bin'
```

For all workflows and reference types, download the full export (about 206 GB).

```powershell
hf download nihui-szyl/h3-ncnn --local-dir model --include 'h3/*'
```

```text
model/h3/
    LICENSE
    NOTICE
    processor/
    text_encoder/
    audio_vae/
    vae/
    vision/
    transformer/
        fl2va/
        ref2va/
```

T2VA and FL2VA share the `fl2va` core. Ref2VA uses the `ref2va` core. For audio input, include the audio VAE encoder.

## INT4 weights

W4A16 and W4A8 use the same ncnn Gemm weights. The tested export uses `18=401` with 64 weights per group and FP32 scales. It keeps the biases, dynamic Gemms and explicit FP32 projections unchanged. W4A8 dynamically quantizes activations in eligible Gemms. Setting the environment variable alone cannot convert BF16 weights.

| Network | INT4 Gemms | Packed weight file size in bytes |
| --- | ---: | ---: |
| Text encoder | 250 | 13,715,507,200 |
| T2VA and FL2VA | 313 | 11,294,911,524 |
| Ref2VA | 313 | 11,294,911,524 |

If you already have a complete INT4 model, point `-m` at its root. If you have only the three converted `.param` and `.bin` pairs, start with a new `model/h3-int4` directory. Keep the original BF16 directory intact. Copy each converted pair into the matching relative location.

```text
model/h3-int4/
    text_encoder/text_encoder.ncnn.{param,bin}
    transformer/fl2va/transformer-core.ncnn.{param,bin}
    transformer/ref2va/transformer-core.ncnn.{param,bin}
```

Keep the supplied notices and check the files against the distributor's SHA-256 manifest. To complete the model, copy the following shared resources from the [matching base export](https://huggingface.co/nihui-szyl/h3-ncnn/tree/61c41b418728c618d89d8626f706f0144a2c3c4c/h3), preserving their paths.

- `processor/`, `vision/`, `vae/` and `audio_vae/`
- `text_encoder/embedding.bin`
- `transformer/fl2va/fixed-build/` and `transformer/ref2va/fixed-build/`

The three packed weight files total 33.81 GiB, down from 120.18 GiB. The shared resources require about 61.75 GiB for all workflows. A full BF16 download into this directory would overwrite the INT4 pairs.

## Generate a video

### BF16

```powershell
.\run.ps1 -m model/h3 -t t2va -p 'A red ceramic teapot rotates on a table.' `
    -s '832,480' -f 124 -l 50 -r 42 -o teapot-bf16.webm
```

### W4A8

The following command uses the [benchmark settings](README.md#text-to-video-benchmark). Set `$env:NCNN_CUDA_GEMM_W4A8 = '0'` to select W4A16, the default for INT4 weights.

```powershell
$env:NCNN_CUDA_GEMM_W4A8 = '1'
.\run.ps1 -m model/h3-int4 -t t2va -p 'A red ceramic teapot rotates on a table.' `
    -s '832,480' -f 124 -l 50 -r 42 --ram-budget 14336 --vram-budget 13952 `
    -o teapot-w4a8.webm
```

For a quick pipeline check, use `-s '256,256' -f 22 -l 3`. This runs two denoising passes with the standard scheduler. Use the full schedule to evaluate image quality.

### First and last frames

```powershell
.\run.ps1 -m model/h3 -t fl2va -i first.png --last-image last.png `
    -p 'The paper boat drifts across the pond. Water laps against the bank.' `
    -s '832,480' -f 56 -o boat.webm
```

For longer videos, supply keyframes in order with repeated `-i` options. Set one `-f` value per segment. Supply one shared prompt or one `-p` per segment. Adjacent segments share their boundary frame.

### Multimodal references

```powershell
.\run.ps1 -m model/h3 -t ref2va -i bell.png --reference-audio bell.wav `
    -p 'The brass bell in <Picture 1> swings gently and rings twice as in <Audio 1>.' `
    -s '832,480' -f 56 -o bell.webm
```

Replace the example files with your own. Use `--reference-video motion.webm` for a video reference. Its audio track is included when present.

## LoRA

Use floating-point model weights for LoRA. The runtime applies the updates as it loads the model.

```powershell
.\run.ps1 -m model/h3 -t t2va --lora adapter.safetensors --lora-scale 0.8 `
    -p 'A sailboat crosses a lake at sunrise.' -s '832,480' -f 56 -o sailboat.webm
```

Repeat `--lora` to combine adapters. Supply scales in the same order. The pi-H3 presets require `transformer/pi-h3.safetensors` in the model directory. Keep the original adapter filename so the runtime can identify its schedule.

## Modulation cache

The program looks for a matching BF16 bank before sampling. On a cache miss it computes the modulations and saves a bank under `%TEMP%\ncnn_cuda_h3\banks`. The first run can take longer. To prepare a portable bank in a writable model directory, run the following command.

```powershell
.\run.ps1 -m model/h3 -t t2va -l 50 --bake-modulations none
```

## Memory planning

Use `--estimate-memory` with the same model, prompt, resolution, frame count and references you intend to use. The command exits before sampling.

```powershell
$env:NCNN_CUDA_GEMM_W4A8 = '1'
.\run.ps1 -m model/h3-int4 -t t2va -p 'A red ceramic teapot rotates on a table.' `
    -s '1920,1088' -f 124 -l 50 -r 42 --estimate-memory --ram-budget 4096 --vram-budget 13952
```

These **estimates** use 75,904 rows and a cached BF16 bank on an RTX 4080 SUPER. The stages run separately. Use the largest stage estimate and leave room for the driver and other applications.

| VRAM budget (MiB) | Text encoder (MiB) | DiT (MiB) | Video decoder (MiB) | Weights streamed per DiT forward (MiB) |
| ---: | ---: | ---: | ---: | ---: |
| 13,952 | 13,942 | 13,935 | 11,550 | 6,533 |
| 12,288 | 12,254 | 12,281 | 11,550 | 8,187 |
| 8,192 | 8,176 | 9,698 (over budget) | 8,092 | 10,770 |

With a 13,952 MiB budget, building a missing modulation bank has a separate estimated VRAM peak of 13,936 MiB. The decoder needs about 3,361 MiB of host RAM. The planner will reject `--ram-budget 3200` for this example.

The [planner](src/memory_budget.cpp) accounts for tensor lifetimes and temporary storage. It can stream projections and split the feed-forward network into row tiles. [AdaLN](src/tile_compute.cpp) runs in batches of up to 1,024 rows. Attention still sees the entire sequence. If the plan exceeds the available budget, reduce the frame count, resolution or reference size.

## Command-line options

Run `.\run.ps1 -h` to see the available options.

| Option | Description |
| --- | --- |
| `-t TYPE` | `t2va` (default), `fl2va` or `ref2va` |
| `-m DIR` | Model directory, default `model/h3` |
| `-p TEXT` | Prompt for a clip or an FL2VA segment |
| `-o PATH` | Output file, default `output.webm`. Use `.mkv` for lossless output. |
| `-s WIDTH,HEIGHT` | Positive multiples of 32, up to 4096 on either axis |
| `-f N` | Frames per segment, default 124. Requests from 6 to 345 round up to the next valid length of `17n + 5`, starting at 22. |
| `-l N` | Schedule points including zero, default 50 or the adapter preset |
| `-r N` | Sampling seed, default 42 |
| `-g 0` | Logical device 0. Set `CUDA_VISIBLE_DEVICES` before launch to select a physical GPU. |
| `-i PATH`, `--last-image PATH` | Ordered keyframes or reference images, and an optional final FL2VA frame |
| `--reference-video PATH` | WebM or MKV for Ref2VA |
| `--reference-audio PATH` | WAV, WebM or MKV for FL2VA or Ref2VA |
| `--reference-short-edge N` | Ref2VA image short edge, default 2048 |
| `--reference-video-short-edge N` | Ref2VA video short edge, default 768 |
| `--lora PATH`, `--lora-scale VALUE` | Adapter file and strength, default 1 |
| `--bake-modulations TYPE` | Prepare a bank for `none`, `video`, `audio` or `both` and exit |
| `--ram-budget MiB`, `--vram-budget MiB` | Host and device memory budgets, default 0 for automatic planning |
| `--estimate-memory` | Print the memory plan and exit |
