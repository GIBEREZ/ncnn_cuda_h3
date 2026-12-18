# MiniMax-H3 ncnn CUDA

**English** · [简体中文](#简体中文)

Generate a video with stereo audio from a prompt, keyframes or multimodal references on an NVIDIA GPU. This port follows [h3-ncnn-vulkan](https://github.com/nihui/h3-ncnn-vulkan) and runs standard [ncnn](https://github.com/Tencent/ncnn) model files through [ncnn-cuda](https://github.com/GIBEREZ/ncnn-cuda).

[Build on Windows](#build-from-source) · [Download weights](USAGE.md#model-files) · [Run examples](USAGE.md#generate-a-video) · [Plan memory](USAGE.md#memory-planning) · [CLI reference](USAGE.md#command-line-options)

| Workflow | Input |
| --- | --- |
| T2VA | Text prompt |
| FL2VA | First, intermediate or last keyframes with optional audio |
| Ref2VA | Up to 9 images, 3 videos and 3 audio files |

The text encoder and DiT support BF16 and packed INT4 weights. W4A16 and W4A8 use the same INT4 files. The runtime streams weights and tiles DiT and VAE execution to fit the requested memory budgets. It writes 24 fps WebM or lossless Matroska files. Tokenization, inference and media output run in the native executable.

For repeated shots, [batch jobs or keep a worker running](USAGE.md#batch-and-service). The planner tries to keep the full DiT on the GPU throughout denoising. You can also [merge a fixed LoRA offline](USAGE.md#offline-lora-fusion) to remove its per-step projection work.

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

---

## 简体中文

[English](#minimax-h3-ncnn-cuda) · **简体中文**

在 NVIDIA GPU 上，使用文字提示词、关键帧或多模态参考素材，生成带立体声音轨的视频。本项目沿用 [h3-ncnn-vulkan](https://github.com/nihui/h3-ncnn-vulkan) 的推理流程，通过 [ncnn-cuda](https://github.com/GIBEREZ/ncnn-cuda) 加载和运行标准 [ncnn](https://github.com/Tencent/ncnn) 模型。

[在 Windows 上编译](#从源码编译) · [下载权重](USAGE.md#模型文件) · [生成视频](USAGE.md#生成视频) · [规划显存与内存](USAGE.md#显存与内存规划) · [命令行参数](USAGE.md#命令行参数)

| 生成模式 | 输入 |
| --- | --- |
| T2VA（文生视频） | 文字提示词 |
| FL2VA（关键帧生成视频） | 首帧、中间关键帧或尾帧，可同时提供音频 |
| Ref2VA（参考素材生成视频） | 最多 9 张图片、3 段视频和 3 段音频 |

文本编码器和 DiT 支持 BF16 权重和打包的 INT4 权重。W4A16 与 W4A8 共用同一套 INT4 文件。程序会根据内存和显存预算，按需传输权重，并对 DiT 和 VAE 分块计算。分词、推理和音视频输出均由本地可执行程序完成，可输出 24 帧/秒的 WebM 或无损 Matroska 视频。

连续生成多个镜头时，可以使用[批量推理或常驻服务](USAGE.md#批量推理与常驻服务)。显存足够时，程序会在整个去噪阶段将全部 DiT 权重留在显卡上。使用固定的 LoRA 时，还可以[离线融合权重](USAGE.md#离线融合-lora)，省去每步的低秩投影计算。

### 从源码编译

在 Windows x64 上安装 Git、Visual Studio C++ 生成工具、Windows SDK、CMake 3.24 或更高版本、Ninja、CUDA Toolkit 和 cuDNN。将 `CUDA_PATH` 指向 CUDA Toolkit 安装目录，确保编译器和 CMake 能找到 cuDNN 的头文件和库，并将运行时 DLL 所在目录加入 `PATH`。

编译项目自带的 libvpx 需要 MSYS2。请在 MSYS2 终端中运行 `pacman -S --needed make perl nasm`。如果 MSYS2 安装在 `C:\msys64` 以外的位置，请在 PowerShell 中将 `$env:MSYS2_ROOT` 设为实际安装目录。若已安装静态编解码库，可通过 `build.ps1` 的 `-MediaPrefix` 参数指定安装目录。

在 PowerShell 中运行以下命令。首次编译时，构建脚本会下载指定版本的编解码库源码。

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

[指定的 ncnn-cuda 版本](https://github.com/GIBEREZ/ncnn-cuda/commit/70192f264923306d3930134b880e4a6d926e1ea0) 包含分块注意力、W4A8 Gemm 算法分派和 Convolution3D 修复。默认按本机 GPU 架构编译。也可以用 `-Arch` 指定目标架构的 SM 编号，例如 RTX 4080 SUPER 使用 `-Arch 89`。

### 生成第一个视频

按[模型文件说明](USAGE.md#模型文件)将 BF16 模型放在 `model/h3`，然后从仓库根目录运行以下命令。启动脚本会为 `build\src\ncnn_cuda_h3.exe` 设置 CUDA 运行时的搜索路径。

```powershell
.\run.ps1 -m model/h3 -t t2va -p 'A red ceramic teapot rotates on a table.' `
    -s '832,480' -f 124 -l 50 -r 42 -o teapot.webm
```

[使用指南](USAGE.md#简体中文)介绍了 INT4 模型配置、关键帧、参考素材、[2、4、6 步加速采样](USAGE.md#加速采样)、LoRA 适配器以及内存与显存估算。

### 文生视频性能

在 RTX 4080 SUPER 16 GB 上，使用 [W4A8](USAGE.md#w4a8-文生视频) 完整生成了一段时长 5.17 秒、带立体声音轨的视频。采样时间表共有 50 个时间点，其中最后一个为零，因此 DiT 实际执行了 49 次前向计算。

| 分辨率 | 帧数 | 第 1 步 | 第 2 步 | 平均每步 | DiT 总耗时 | 端到端耗时 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 832 × 480 | 124 | 24.38 秒 | 24.04 秒 | 24.09 秒 | 1,180.20 秒 | 21 分 16 秒 |

本次运行复用了 BF16 调制参数缓存。条件编码耗时 19.42 秒，加载 DiT 耗时 14.88 秒，解码及音视频输出耗时 61.10 秒。进程的私有提交内存峰值为 14,825 MiB，专用显存峰值为 14,108 MiB。显卡驱动和其他应用也会占用显存。

### 项目结构

| 路径 | 内容 |
| --- | --- |
| `build.ps1`、`run.ps1` | Windows 编译与启动脚本 |
| `cmake/` | 编解码库查找与构建模块 |
| `src/` | 所有 C++ 和 CUDA 源文件、头文件、应用程序清单及构建目标定义 |
| [USAGE.md](USAGE.md#简体中文) | 模型目录结构、推理命令及内存、显存规划 |

后端源码、模型权重和构建产物分别保存在本地的 `ncnn-cuda/`、`model/` 和 `build/` 目录中。

### 致谢与许可

- [MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3) 和 [Vulkan 原版实现](https://github.com/nihui/h3-ncnn-vulkan)
- 图像处理与分词代码改编自 [h3image-ncnn-vulkan](https://github.com/nihui/h3image-ncnn-vulkan) 和 [qwenimage-ncnn-vulkan](https://github.com/nihui/qwenimage-ncnn-vulkan)
- 图像编解码使用 [libjpeg-turbo](https://github.com/libjpeg-turbo/libjpeg-turbo)、[libpng](https://github.com/pnggroup/libpng)、[libwebp](https://github.com/webmproject/libwebp) 和 [zlib-ng](https://github.com/zlib-ng/zlib-ng)
- 音视频编解码与封装使用 [libvpx](https://github.com/webmproject/libvpx)、[Opus](https://github.com/xiph/opus) 和 [libwebm](https://github.com/webmproject/libwebm)

项目源码采用 Apache-2.0 许可证，完整许可条款和第三方声明见 [LICENSE](LICENSE)。模型权重依据 [MiniMax H3 社区许可证](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE) 单独分发。
