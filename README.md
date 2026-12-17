# MiniMax-H3 ncnn CUDA

Generate video and stereo audio from text, keyframes or multimodal references with [MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3) on an NVIDIA GPU.

This CUDA port follows the inference pipeline of [h3-ncnn-vulkan](https://github.com/nihui/h3-ncnn-vulkan). It uses [ncnn-cuda](https://github.com/GIBEREZ/ncnn-cuda) and standard [ncnn](https://github.com/Tencent/ncnn) model files.

[Build from source](#build-from-source) · [Download weights](#download) · [Run examples](#example-command) · [Convert to INT4](docs/quantization.md) · [Plan GPU memory](docs/dit-tiling.md)

## Features

<table>
<tr>
<td valign="top">

- **CUDA** inference with tiled attention
- **BF16** text encoder and DiT
- **FP32** vision encoder and VAEs
- **W4A16** and **W4A8** with the same INT4 weights
- Automatic weight streaming and tiled DiT and video VAE execution

</td>
<td valign="top">

- Text, keyframes and multimodal references
- Configurable resolution and clip length
- **24 fps** video with stereo audio
- Intermediate keyframes for longer clips
- LoRA adapters and cached modulation banks
- Lossy **WebM** and lossless **Matroska** output

</td>
</tr>
</table>

### Text-to-video benchmark

One complete Windows run on a **GeForce RTX 4080 SUPER 16 GB** generated a 5.17-second clip with stereo audio. The prompt was *A red ceramic teapot rotates on a table.* The [W4A8 example](#example-command) reproduces the settings.

| Model | Resolution | Frames | First DiT step | Second DiT step | Mean of 49 steps | Total generation |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| H3 W4A8 | 832 × 480 | 124 | 24.38 s | 24.04 s | 24.09 s | 21 min 16 s |

The standard 50-point schedule includes the final zero, giving **49 DiT forwards**. Conditioning took 19.42 s, DiT loading 14.88 s, denoising 1,180.20 s, and VAE decoding and media output 61.10 s. The run reused a cached BF16 modulation bank.

| Memory | Planner budget | Measured process peak |
| --- | ---: | ---: |
| Host RAM | 14,336 MiB | 14,825 MiB private commit |
| GPU memory | 13,952 MiB | 14,108 MiB dedicated VRAM |

The budgets guide weight placement and tiling. Leave headroom for the driver and other applications. Total GPU memory in use across the board peaked at 15,921 MiB. The [1920 × 1088 memory table](docs/dit-tiling.md#estimate-memory-before-generating-a-video) gives planner estimates only.

## Download

[Build the executable](#build-from-source) and download the converted model separately from [Hugging Face](https://huggingface.co/nihui-szyl/h3-ncnn/tree/main/h3) or [ModelScope](https://www.modelscope.cn/models/nihuisyzl/h3-ncnn). Run the PowerShell examples from the repository root.

### Prepare model files

The default directory is `model/h3`. Use `-m` to select another model directory.

```text
model/
    h3/
        LICENSE
        NOTICE
        processor/
        text_encoder/
        vae/
        audio_vae/
        transformer/
            fl2va/
            ref2va/
        vision/
```

For **BF16 text-to-video and audio**, download the following subset with the Hugging Face CLI. Allow about 128 GB. Keep `fixed-build` alongside the prepared 50-point modulation bank.

```powershell
hf download nihui-szyl/h3-ncnn --local-dir model `
    --include 'h3/LICENSE' `
    --include 'h3/NOTICE' `
    --include 'h3/processor/*' `
    --include 'h3/text_encoder/*' `
    --include 'h3/vae/decoder.ncnn.*' `
    --include 'h3/audio_vae/decoder.ncnn.*' `
    --include 'h3/transformer/fl2va/transformer-core.ncnn.*' `
    --include 'h3/transformer/fl2va/fixed-build/modulations.ncnn.*' `
    --include 'h3/transformer/fl2va/fixed-modulations-bf16-steps50-none.bin'
```

<details>
<summary>Additional files for keyframes, references and INT4 conversion</summary>

For image keyframes, add the vision encoder, spatial VAE encoder and matching modulation bank.

```powershell
hf download nihui-szyl/h3-ncnn --local-dir model `
    --include 'h3/vision/*' `
    --include 'h3/vae/encoder_spatial.ncnn.*' `
    --include 'h3/transformer/fl2va/fixed-modulations-bf16-steps50-video.bin'
```

For all reference types or the INT4 converter, download the full model directory, about 206 GB. The converter processes the text encoder and **both** DiT cores.

```powershell
hf download nihui-szyl/h3-ncnn --local-dir model --include 'h3/*'
```

</details>

### INT4 weights

Follow the [INT4 conversion guide](docs/quantization.md) to create `model/h3-int4`. The converter writes standard ncnn Gemm weights with `18=401` and groups of 64. The three converted weight files shrink from 120.18 GiB to 33.81 GiB. Other model assets are still required.

| Path | Model directory | Gemm activation precision |
| --- | --- | --- |
| BF16 | `model/h3` | BF16 for the text encoder and DiT |
| W4A16 | `model/h3-int4` | 16-bit activations, the default for INT4 |
| W4A8 | `model/h3-int4` | Dynamic INT8 activation quantization for eligible Gemms |

## About MiniMax-H3

All three workflows generate video and sound together. T2VA and FL2VA share the DiT under `transformer/fl2va`. Ref2VA uses `transformer/ref2va`.

| Workflow | Input | Command |
| --- | --- | --- |
| T2VA | Text prompt | `-t t2va` |
| FL2VA | First, intermediate or last keyframes, with optional audio | `-t fl2va` |
| Ref2VA | Up to 9 images, 3 videos and 3 audio files | `-t ref2va` |

## Usage

### Requirements

Use an NVIDIA GPU with a compatible CUDA driver, CUDA runtime and cuDNN. The native executable handles tokenization, inference and media output without Python, PyTorch or FFmpeg. The Python conversion script and Hugging Face CLI are separate preparation tools.

Use `--estimate-memory` with the same model, prompt, resolution, frame count and references as the intended run. It prints per-stage estimates and exits before inference.

```powershell
.\run.ps1 -m model/h3 -t t2va -p 'A red ceramic teapot rotates on a table.' `
    -s '832,480' -f 124 -l 50 --estimate-memory
```

### Example command

**Text to video and audio (BF16)**

```powershell
.\run.ps1 -m model/h3 -t t2va -p 'A red ceramic teapot rotates on a table.' `
    -s '832,480' -f 124 -l 50 -r 42 -o teapot-bf16.webm
```

**Text to video and audio (W4A8 benchmark)**

```powershell
$env:NCNN_CUDA_GEMM_W4A8 = '1'
.\run.ps1 -m model/h3-int4 -t t2va -p 'A red ceramic teapot rotates on a table.' `
    -s '832,480' -f 124 -l 50 -r 42 --ram-budget 14336 --vram-budget 13952 `
    -o teapot-w4a8.webm
```

Set `$env:NCNN_CUDA_GEMM_W4A8 = '0'` to use W4A16 with the same directory. For a quick pipeline check, use `-s '256,256' -f 22 -l 3`. Two denoising passes are enough to exercise the pipeline. Use the full schedule to judge visual quality.

**First and last frames to video and audio**

```powershell
.\run.ps1 -m model/h3 -t fl2va -i first.png --last-image last.png `
    -p 'The paper boat drifts across the pond. Water laps against the bank.' `
    -s '832,480' -f 56 -o boat.webm
```

For a longer video, supply keyframes in order with repeated `-i` options. Give each adjacent pair one `-f` value and use either a shared prompt or one `-p` per segment. Adjacent clips share their boundary frame.

**Multimodal references to video and audio**

```powershell
.\run.ps1 -m model/h3 -t ref2va -i bell.png --reference-audio bell.wav `
    -p 'The brass bell in <Picture 1> swings gently and rings twice as in <Audio 1>.' `
    -s '832,480' -f 56 -o bell.webm
```

Replace the example filenames with your own files. Use `--reference-video motion.webm` to supply a video reference. Its audio track is included when present.

### LoRA

Use the floating-point model directory for LoRA. The runtime patches floating-point weights as it loads them. Packed INT4 projections cannot accept these patches.

```powershell
.\run.ps1 -m model/h3 -t t2va --lora adapter.safetensors --lora-scale 0.8 `
    -p 'A sailboat crosses a lake at sunrise.' -s '832,480' -f 56 -o sailboat.webm
```

Repeat `--lora` to combine adapters. Give the corresponding scales in the same order. The pi-H3 presets also need `transformer/pi-h3.safetensors`. Keep the original adapter filename so the runtime can identify the schedule.

### Modulation cache

The runtime checks for a matching precomputed BF16 bank before sampling. On a cache miss it computes the modulations and saves a local bank under `%TEMP%\ncnn_cuda_h3\banks`. This adds work on the first run. To prepare a portable bank in a writable model directory, run the following command.

```powershell
.\run.ps1 -m model/h3 -t t2va -l 50 --bake-modulations none
```

### Full usage

Run `.\run.ps1 -h` for command-line help. Quote the resolution in PowerShell so the program receives a single argument.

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

## Build from source

### Windows x64

Install Git, Visual Studio with the x64 C++ tools and Windows SDK, CMake 3.24 or newer, Ninja, the CUDA Toolkit and cuDNN. Set `CUDA_PATH` to the toolkit directory. Make cuDNN headers and libraries discoverable by the compiler and CMake, and put the runtime DLLs on `PATH`.

The bundled libvpx build needs MSYS2 with `make`, `perl` and `nasm`. Install them with `pacman -S --needed make perl nasm` in the MSYS2 shell. If MSYS2 is outside `C:\msys64`, set `$env:MSYS2_ROOT` to its installation directory in PowerShell.

```powershell
git clone https://github.com/GIBEREZ/ncnn_cuda_h3.git
cd ncnn_cuda_h3
git init -q ncnn-cuda
git -C ncnn-cuda remote add origin https://github.com/GIBEREZ/ncnn-cuda.git
git -C ncnn-cuda fetch --depth 1 origin 70192f264923306d3930134b880e4a6d926e1ea0
git -C ncnn-cuda checkout --detach FETCH_HEAD
.\build.ps1 -Arch 89 -Jobs 8
.\run.ps1 -h
```

The [tested ncnn-cuda revision](https://github.com/GIBEREZ/ncnn-cuda/commit/70192f264923306d3930134b880e4a6d926e1ea0) includes the Convolution3D fix, W4A8 Gemm dispatch and tiled SDPA. No extra patches are needed. Use `-Arch 89` for the RTX 4080 SUPER or omit `-Arch` to target the local GPU. CMake downloads the pinned codec sources during the first build. Use `-MediaPrefix` to reuse a static codec installation.

The executable is `build\src\ncnn_cuda_h3.exe`. The launcher `run.ps1` sets up the CUDA search path for the child process.

### Tests

```powershell
$env:PATH = "$env:CUDA_PATH\bin\x64;$env:CUDA_PATH\bin;$env:PATH"
ctest --test-dir build --output-on-failure
```

The seven model-free tests exercise Convolution3D, BF16, W8A8, W4A16, W4A8 and tiled execution. With both model directories present at configuration time, CTest also checks the DiT memory plans. See [DiT regression tests](docs/dit-tiling.md#regression-tests) for output comparisons using real weights.

After running the W4A8 example, verify the frame count, dimensions and stereo audio with `.\build\h3_check_video.exe teapot-w4a8.webm 832 480 124`.

## Original MiniMax-H3 project

- [MiniMax-H3 model and documentation](https://huggingface.co/MiniMaxAI/MiniMax-H3)
- [Original Vulkan implementation by nihui](https://github.com/nihui/h3-ncnn-vulkan)

## Other open-source code used

- Inference and quantization with [ncnn](https://github.com/Tencent/ncnn) and [ncnn-cuda](https://github.com/GIBEREZ/ncnn-cuda)
- Image processing and tokenization adapted from [h3image-ncnn-vulkan](https://github.com/nihui/h3image-ncnn-vulkan) and [qwenimage-ncnn-vulkan](https://github.com/nihui/qwenimage-ncnn-vulkan)
- Image codecs from [libjpeg-turbo](https://github.com/libjpeg-turbo/libjpeg-turbo), [libpng](https://github.com/pnggroup/libpng), [libwebp](https://github.com/webmproject/libwebp) and [zlib-ng](https://github.com/zlib-ng/zlib-ng)
- Video, audio and containers from [libvpx](https://github.com/webmproject/libvpx), [Opus](https://github.com/xiph/opus) and [libwebm](https://github.com/webmproject/libwebm)

## License

See [LICENSE](LICENSE) for the Apache-2.0 source license and third-party notices. The original checkpoint and converted weights are distributed separately under the [MiniMax H3 Community License](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE).
