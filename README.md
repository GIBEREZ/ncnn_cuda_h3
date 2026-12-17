# MiniMax-H3 ncnn CUDA

Generate a video with stereo audio from a prompt, keyframes or multimodal references on an NVIDIA GPU. This port follows [h3-ncnn-vulkan](https://github.com/nihui/h3-ncnn-vulkan) and runs standard [ncnn](https://github.com/Tencent/ncnn) model files through [ncnn-cuda](https://github.com/GIBEREZ/ncnn-cuda).

[Build on Windows](#build-from-source) · [Download weights](USAGE.md#model-files) · [Run examples](USAGE.md#generate-a-video) · [Plan memory](USAGE.md#memory-planning) · [CLI reference](USAGE.md#command-line-options)

| Workflow | Input |
| --- | --- |
| T2VA | Text prompt |
| FL2VA | First, intermediate or last keyframes with optional audio |
| Ref2VA | Up to 9 images, 3 videos and 3 audio files |

The text encoder and DiT support BF16 and packed INT4 weights. W4A16 and W4A8 use the same INT4 files. The runtime streams weights and tiles DiT and VAE execution to fit the requested memory budgets. It writes 24 fps WebM or lossless Matroska files. Tokenization, inference and media output run in the native executable.

## Build from source

Use Windows x64 with Git, Visual Studio C++ build tools, the Windows SDK, CMake 3.24 or newer, Ninja, the CUDA Toolkit and cuDNN. Set `CUDA_PATH` to the toolkit directory. Make cuDNN headers and libraries available to the compiler and CMake, and put the runtime DLLs on `PATH`.

The bundled libvpx build requires MSYS2. Run `pacman -S --needed make perl nasm` in its shell. Set `$env:MSYS2_ROOT` in PowerShell if MSYS2 is installed outside `C:\msys64`. If you have a static codec installation, pass its directory to `build.ps1` with `-MediaPrefix`.

Run these commands in PowerShell. The first build downloads the pinned codec sources.

```powershell
git clone https://github.com/GIBEREZ/ncnn_cuda_h3.git
cd ncnn_cuda_h3
git init -q ncnn-cuda
git -C ncnn-cuda remote add origin https://github.com/GIBEREZ/ncnn-cuda.git
git -C ncnn-cuda fetch --depth 1 origin 70192f264923306d3930134b880e4a6d926e1ea0
git -C ncnn-cuda checkout --detach FETCH_HEAD
.\build.ps1 -Jobs 8
.\run.ps1 -h
```

The [pinned backend](https://github.com/GIBEREZ/ncnn-cuda/commit/70192f264923306d3930134b880e4a6d926e1ea0) includes tiled attention, W4A8 Gemm dispatch and the Convolution3D fix. The default build targets the local GPU. To target a specific architecture, pass an SM number such as `-Arch 89` for the RTX 4080 SUPER.

## First video

[Prepare the BF16 model](USAGE.md#model-files) in `model/h3`. Run from the repository root. The launcher sets up the CUDA runtime path for `build\src\ncnn_cuda_h3.exe`.

```powershell
.\run.ps1 -m model/h3 -t t2va -p 'A red ceramic teapot rotates on a table.' `
    -s '832,480' -f 124 -l 50 -r 42 -o teapot.webm
```

Use [the usage guide](USAGE.md) for INT4 setup, keyframes, references, [2, 4 and 6-step sampling](USAGE.md#accelerated-sampling), LoRA and memory estimates.

## Text-to-video benchmark

One complete [W4A8 run](USAGE.md#w4a8) on an RTX 4080 SUPER 16 GB produced a 5.17-second clip with stereo audio. The 50-point schedule includes the final zero, giving 49 DiT forwards.

| Resolution | Frames | First step | Second step | Mean per step | DiT total | End to end |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 832 × 480 | 124 | 24.38 s | 24.04 s | 24.09 s | 1,180.20 s | 21 min 16 s |

This run reused a cached BF16 modulation bank. Conditioning took 19.42 s, DiT loading 14.88 s and decoding with media output 61.10 s. Peak process memory was 14,825 MiB of private commit and 14,108 MiB of dedicated VRAM. Other applications and the driver also consume VRAM.

## Project layout

| Path | Contents |
| --- | --- |
| `build.ps1`, `run.ps1` | Windows build and launch commands |
| `cmake/` | Codec discovery and build modules |
| `src/` | All C++ and CUDA sources and headers, the application manifest and target definitions |
| [USAGE.md](USAGE.md) | Model layout, inference commands and memory planning |

The backend checkout, weights and build outputs live locally in `ncnn-cuda/`, `model/` and `build/`.

## Credits and license

- [MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3) and the [original Vulkan implementation](https://github.com/nihui/h3-ncnn-vulkan)
- Image processing and tokenization adapted from [h3image-ncnn-vulkan](https://github.com/nihui/h3image-ncnn-vulkan) and [qwenimage-ncnn-vulkan](https://github.com/nihui/qwenimage-ncnn-vulkan)
- Image codecs from [libjpeg-turbo](https://github.com/libjpeg-turbo/libjpeg-turbo), [libpng](https://github.com/pnggroup/libpng), [libwebp](https://github.com/webmproject/libwebp) and [zlib-ng](https://github.com/zlib-ng/zlib-ng)
- Video, audio and containers from [libvpx](https://github.com/webmproject/libvpx), [Opus](https://github.com/xiph/opus) and [libwebm](https://github.com/webmproject/libwebm)

See [LICENSE](LICENSE) for the Apache-2.0 source license and third-party notices. Model weights are distributed separately under the [MiniMax H3 Community License](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE).
