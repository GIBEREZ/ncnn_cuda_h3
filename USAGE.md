# MiniMax-H3 CUDA usage

**English** · [简体中文](#简体中文)

[Build the application](README.md#build-from-source) before running these PowerShell examples from the repository root. Quote each resolution so PowerShell passes it as a single argument. Set `CUDA_VISIBLE_DEVICES` before launch to select a physical GPU. The program uses logical device 0.

[Model files](#model-files) · [INT4](#int4-weights) · [Examples](#generate-a-video) · [Acceleration](#accelerated-sampling) · [LoRA](#lora) · [Modulation cache](#modulation-cache) · [Memory](#memory-planning) · [Options](#command-line-options)

## Model files

| Download | Local directory | What to install |
| --- | --- | --- |
| [W4A8 on ModelScope · GIBEREZ/MiniMax-H3-ncnn-W4A8](https://www.modelscope.cn/models/GIBEREZ/MiniMax-H3-ncnn-W4A8) | `model/h3-int4` | Quantized weights plus the [shared files from the base model](#int4-weights) |
| BF16 base model on [ModelScope](https://www.modelscope.cn/models/nihuisyzl/h3-ncnn) or [Hugging Face](https://huggingface.co/nihui-szyl/h3-ncnn/tree/main/h3) | `model/h3` | Choose the components for your workflow below |

Keep the license and notices with the files. Point `-m` at the directory containing `processor/`, `text_encoder/` and `transformer/`. The examples below use the Hugging Face CLI for the base model.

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

Copy the quantized files from ModelScope into a separate `model/h3-int4` directory. Preserve the relative paths and the `.MODIFIED.txt` notices. Each pair consists of a `.param` and a `.bin` file.

```text
model/h3-int4/
    text_encoder/text_encoder.ncnn.{param,bin}
    transformer/fl2va/transformer-core.ncnn.{param,bin}
    transformer/ref2va/transformer-core.ncnn.{param,bin}
```

Check the files listed in `SHA256SUMS`. Copy the following resources from the [matching base export](https://huggingface.co/nihui-szyl/h3-ncnn/tree/61c41b418728c618d89d8626f706f0144a2c3c4c/h3) into `model/h3-int4`, preserving their paths.

| Workflow | Shared files from the base model |
| --- | --- |
| Text to video | `processor/`, `text_encoder/embedding.bin`, `vae/decoder.ncnn.*`, `audio_vae/decoder.ncnn.*`, `transformer/fl2va/fixed-build/modulations.ncnn.*` |
| All workflows | `processor/`, `text_encoder/embedding.bin`, `vision/`, `vae/`, `audio_vae/`, `transformer/fl2va/fixed-build/` and `transformer/ref2va/fixed-build/` |

For text to video, only the quantized text encoder and `fl2va` pairs are needed. You can skip `ref2va`. Keep `fixed-build/` even when using a [precomputed modulation cache](#modulation-cache).

The three packed weight files total 33.81 GiB, down from 120.18 GiB. The shared resources require about 61.75 GiB for all workflows. A full BF16 download into this directory would overwrite the INT4 pairs.

## Generate a video

### BF16

```powershell
.\run.ps1 -m model/h3 -t t2va -p 'A red ceramic teapot rotates on a table.' `
    -s '832,480' -f 124 -l 50 -r 42 -o teapot-bf16.webm
```

### W4A8

The following command uses the [benchmark settings](README.md#text-to-video-benchmark). Set `$env:NCNN_CUDA_GEMM_W4A8 = '0'` to select W4A16, the default for INT4 weights. Omit `--dit-precision fp16` for both INT4 modes.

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

## Accelerated sampling

For T2VA or FL2VA use `--accelerate 2`, `--accelerate 4` or `--accelerate 6`. Each preset selects an adapter, strength 1 and a matching sampling schedule. The number counts actual DiT forwards. Omit `-l`, `--lora` and `--lora-scale`. Ref2VA requires a compatible workflow-specific adapter.

| Preset | Checkpoint | Schedule points | DiT time | End to end |
| --- | --- | ---: | ---: | ---: |
| 2 | [pi-H3 2-step VAE](https://huggingface.co/Lakonik/pi-H3/tree/dc5e89e06d898f014f705e6b1108fa5b25f3b396/pi_h3_2step_adapter) | 3 | 61.44 s | 164.97 s |
| 4 | [pi-H3 4-step VAE](https://huggingface.co/Lakonik/pi-H3/tree/dc5e89e06d898f014f705e6b1108fa5b25f3b396/pi_h3_4step_adapter) | 5 | 110.46 s | 218.53 s |
| 6 | [Turbo V4 step 600 EMA](https://huggingface.co/larryvrh/MiniMax-H3-Turbo-Lora/blob/43a74557ac3f6539db8e0f2a959d03feb7a81480/minimax_h3_turbo_v4_step600_ema.safetensors) | 7 | 161.06 s | 268.49 s |

These W4A8 timings use an RTX 4080 SUPER, 832 × 480, 124 frames and seed 42. The 6-step run reused a modulation bank. Its first run took 582.94 s including 308.11 s to prepare that bank.

Place `adapters/` next to the selected model directory. For pi-H3, put [the shared parameters](https://huggingface.co/nihui-szyl/h3-ncnn/blob/61c41b418728c618d89d8626f706f0144a2c3c4c/h3/transformer/pi-h3.safetensors) under `transformer/` inside the selected model. Use the VAE versions of the adapters. The DWD checkpoints need a separate pixel refiner.

```text
model/
    h3-int4/transformer/pi-h3.safetensors
    adapters/
        pi_h3_2step_adapter/diffusion_pytorch_model.safetensors
        pi_h3_4step_adapter/diffusion_pytorch_model.safetensors
        minimax_h3_turbo_v4_step600_ema.safetensors
```

```powershell
$env:NCNN_CUDA_GEMM_W4A8 = '1'
.\run.ps1 -m model/h3-int4 -t t2va --accelerate 4 -s '832,480' -f 124 -r 42 `
    -p 'A red ceramic teapot rotates on a table.' --ram-budget 14336 --vram-budget 13312 -o teapot-4.webm
```

## LoRA

The runtime applies LoRA updates to floating-point weights during loading. For W4A16 and W4A8 it preserves the packed DiT weights and adds the low-rank contribution on the GPU using BF16 factors and FP32 accumulation.

```powershell
.\run.ps1 -m model/h3 -t t2va --lora adapter.safetensors --lora-scale 0.8 `
    -p 'A sailboat crosses a lake at sunrise.' -s '832,480' -f 56 -o sailboat.webm
```

Repeat `--lora` to combine adapters. Supply scales in the same order. The pi-H3 presets require `transformer/pi-h3.safetensors` in the model directory. Keep the original adapter filename so the runtime can identify its schedule.

## Offline LoRA fusion

For repeated shots with the same adapter, export to a **new directory** once. The exporter writes a separate `transformer-core.ncnn.bin` and `manifest.txt`. The packed H3 core needs about 10.52 GiB of free disk space per combination. The original model stays intact.

```powershell
$env:NCNN_CUDA_GEMM_W4A8 = '1'
.\run.ps1 -m model/h3-int4 --accelerate 2 --lora-base model/h3 --export-lora model/fused-pi2-w4
.\run.ps1 -m model/h3-int4 --accelerate 2 --fused-lora model/fused-pi2-w4 `
    -p 'A red ceramic teapot rotates on a table.' -s '832,480' -f 124 -o teapot.webm
```

Keep the source weights and adapters unchanged until export finishes. Use the same model, transformer family, adapter files, order and strengths for export and generation. The original adapters still provide the schedule and modulation tables. The fused core skips the corresponding runtime LoRA updates. For Ref2VA, specify `-t ref2va` and a matching `--lora` when exporting.

**INT4 fusion is lossy.** For packed H3 projections, the exporter reads the original BF16 weights, merges the update in FP32 and quantizes once to ncnn INT4 minmax (`18=401`). Supply the matching BF16 directory with `--lora-base` or keep it under `h3` next to the INT4 directory. Only export needs this BF16 copy. Omit `--lora-base` for floating-point models. Re-export to a new directory after changing weights.

Quantization can erase small adapter updates. Check the image and motion against the same seed without `--fused-lora`. Omitting that flag keeps the runtime BF16 residuals on packed projections.

For the 832×480, 124-frame example above, the two-step fused core used 10,772 MiB of weights and the planner estimated 13,130 MiB for the DiT stage. Runtime LoRA factors add 405 MiB of weights. To check your own budget, append `--estimate-memory --dit-residency required --vram-budget 13312` to the generation command. Remove `--estimate-memory` to run. Check for `DiT streamed Gemm loads: 0` after each step.

### FP16 DiT with a floating-point model

The two-step export below needs about 37.4 GiB of additional disk space. Run the export once per adapter combination. The file keeps the original BF16 format. With `--dit-precision fp16`, CUDA uses FP16 projection weights and activations inside DiT, including streamed layers. The latent input and output projections stay FP32. The text encoder stays BF16 and the VAE stays FP32. A 16 GiB card streams part of this core every step.

H3 residuals can exceed the FP16 limit of 65,504. The FP16 path scales the text and joint residuals by 1/512 and scales the corresponding RMSNorm epsilon by the square of that factor. This preserves the normalization formula while keeping intermediate values in range. This mode disables INT8 attention. The default BF16 and quantized paths keep their original dispatch settings.

```powershell
.\run.ps1 -m model/h3 --accelerate 2 --export-lora model/fused-pi2-float
.\run.ps1 -m model/h3 --accelerate 2 --fused-lora model/fused-pi2-float --dit-precision fp16 `
    --ram-budget 14336 --vram-budget 12288 -s '832,480' -f 124 -r 42 `
    -p 'A red ceramic teapot slowly rotates on a pale oak table in daylight.' -o teapot-fp16.webm
```

## Batch and service

Write one array of CLI strings per line to a UTF-8 file. Each job needs a distinct `-o` path. This example creates two independent videos.

```powershell
$env:NCNN_CUDA_GEMM_W4A8 = '1'
@'
["-p","A red ceramic teapot rotates on a table.","-r","42","-o","red.webm"]
["-p","A blue ceramic teapot in soft morning light.","-r","43","-o","blue.webm"]
'@ | Set-Content -Encoding utf8 shots.jsonl
.\run.ps1 --batch shots.jsonl -m model/h3-int4 --accelerate 2 -s '832,480' -f 124
```

The batch encodes all inputs, denoises all clips with a single DiT load and then decodes each output. It holds intermediate results in host RAM. Split large batches if the memory check fails. Jobs share the same device, model, budgets, DiT precision, residency mode, adapters, step settings and transformer family. T2VA and FL2VA can share a batch. Run Ref2VA separately. A failure stops the batch and does not roll back files already written.

Start a persistent worker from a shell with the CUDA DLLs on PATH.

```powershell
$env:PATH = "$env:CUDA_PATH\bin\x64;$env:CUDA_PATH\bin;$env:PATH"
.\build\src\ncnn_cuda_h3.exe --serve -m model/h3-int4 --accelerate 2 -s '832,480' -f 124
```

Send one UTF-8 JSON array per line on stdin. Use a nested array for a batch. Each line receives one JSON response on stdout with `ok`, `seconds`, `outputs` and `error`. Read diagnostics on stderr separately.

```jsonl
["-p","A teapot.","-o","one.webm"]
[["-p","Clouds.","-o","two.webm"],["-p","Waves.","-o","three.webm"]]
"reset"
"quit"
```

The worker handles one request at a time. It reuses the configured LoRA and the last plain-text encoding up to 16 MiB. It retains the DiT across requests only if the other stages fit alongside it. On 16 GB GPUs, send multiple shots in a single batch to share one DiT load. Send `"reset"` when replacing files in place. `"quit"` or EOF ends the process.

## Modulation cache

For standard W4A8 text-to-video sampling (`-t t2va -l 50`, no references), place the matching optional cache at `model/h3-int4/transformer/fl2va/fixed-modulations-bf16-steps50-none.bin`. BF16 describes the stored modulation values. The runtime checks the DiT core and `fixed-build` files, so a cache from the BF16 model cannot replace the INT4 model's cache.

Look for `using portable BF16 modulation bank` in the log. A hit skips modulation preparation and still runs all 49 DiT forwards. You can change the prompt, seed and resolution. The 2, 4 and 6-step presets use different schedules.

If the portable cache is missing or incompatible, the program checks `%TEMP%\ncnn_cuda_h3\banks` and builds a local cache on a miss. To create a portable cache in a writable model directory without generating a video, run the following command.

```powershell
.\run.ps1 -m model/h3-int4 -t t2va -l 50 --bake-modulations none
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

The [planner](src/memory_budget.cpp) sizes FFN tiles and tracks tensor lifetimes. The default `--dit-residency auto` tries [on-demand AdaLN](src/dit_execution.cpp) to keep all DiT weights on the GPU during denoising. It falls back to budget-based weight streaming and 1,024-row AdaLN tiles. `required` fails before inference if the complete DiT cannot fit. `stream` selects the previous placement policy, which can also keep all weights if space allows. Attention uses the full sequence in every mode. Check for `DiT streamed Gemm loads: 0` on every step. This counter tracks application-level loads only.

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
| `--accelerate N` | Select 2, 4 or 6 DiT forwards for T2VA or FL2VA |
| `-r N` | Sampling seed, default 42 |
| `-g 0` | Logical device 0. Set `CUDA_VISIBLE_DEVICES` before launch to select a physical GPU. |
| `-i PATH`, `--last-image PATH` | Ordered keyframes or reference images, and an optional final FL2VA frame |
| `--reference-video PATH` | WebM or MKV for Ref2VA |
| `--reference-audio PATH` | WAV, WebM or MKV for FL2VA or Ref2VA |
| `--reference-short-edge N` | Ref2VA image short edge, default 2048 |
| `--reference-video-short-edge N` | Ref2VA video short edge, default 768 |
| `--lora PATH`, `--lora-scale VALUE` | Adapter file and strength, default 1 |
| `--bake-modulations TYPE` | Prepare a bank for `none`, `video`, `audio` or `both` and exit |
| `--export-lora DIR`, `--fused-lora DIR` | Export or use a fused DiT core |
| `--lora-base DIR` | Original BF16 model for INT4 export, defaults to sibling `h3` |
| `--dit-precision TYPE` | `bf16` (default) or `fp16` for floating-point DiT weights |
| `--dit-residency MODE` | `auto`, `required` or `stream` |
| `--batch FILE`, `--serve` | Run a JSONL batch or a persistent stdin worker |
| `--ram-budget MiB`, `--vram-budget MiB` | Host and device memory budgets, default 0 for automatic planning |
| `--estimate-memory` | Print the memory plan and exit |

---

## 简体中文

[English](#minimax-h3-cuda-usage) · **简体中文**

请先按 [README 中的步骤编译程序](README.md#从源码编译)，再从项目根目录运行下面的 PowerShell 命令。分辨率要加引号，例如 `'832,480'`，这样 PowerShell 会把宽高作为一个参数传给程序。若要指定物理显卡，请在启动前设置 `CUDA_VISIBLE_DEVICES`。程序使用可见设备中逻辑编号为 0 的显卡。

[模型文件](#模型文件) · [INT4 权重](#int4-权重) · [生成视频](#生成视频) · [加速采样](#加速采样) · [LoRA 适配器](#lora-适配器) · [调制缓存](#调制缓存) · [显存与内存规划](#显存与内存规划) · [命令行参数](#命令行参数)

### 模型文件

| 模型下载 | 本地目录 | 安装内容 |
| --- | --- | --- |
| [魔搭社区 W4A8 量化模型 · GIBEREZ/MiniMax-H3-ncnn-W4A8](https://www.modelscope.cn/models/GIBEREZ/MiniMax-H3-ncnn-W4A8) | `model/h3-int4` | 量化权重及[基础模型的共用文件](#int4-权重) |
| BF16 基础模型 · [魔搭社区](https://www.modelscope.cn/models/nihuisyzl/h3-ncnn) 或 [Hugging Face](https://huggingface.co/nihui-szyl/h3-ncnn/tree/main/h3) | `model/h3` | 按下文的生成模式选择所需组件 |

保留随附的许可证和声明文件。将 `-m` 指向包含 `processor/`、`text_encoder/` 和 `transformer/` 的目录。下方示例使用 Hugging Face 命令行工具下载基础模型。

#### BF16 文生视频所需文件

如果只需要用文字生成带立体声音轨的视频，下载以下文件即可，约需 128 GB 磁盘空间。其中包含默认 50 个时间点所需的预计算调制参数。请保留 `fixed-build` 中的文件，方便切换采样时间表时重新计算调制参数。

```powershell
hf download nihui-szyl/h3-ncnn --local-dir model `
    --include 'h3/LICENSE' 'h3/NOTICE' 'h3/processor/*' 'h3/text_encoder/*' `
    'h3/vae/decoder.ncnn.*' 'h3/audio_vae/decoder.ncnn.*' `
    'h3/transformer/fl2va/transformer-core.ncnn.*' `
    'h3/transformer/fl2va/fixed-build/modulations.ncnn.*' `
    'h3/transformer/fl2va/fixed-modulations-bf16-steps50-none.bin'
```

#### 关键帧和参考素材

使用图片作为关键帧时，还需下载视觉编码器、空间 VAE 编码器和对应的调制参数。

```powershell
hf download nihui-szyl/h3-ncnn --local-dir model `
    --include 'h3/vision/*' 'h3/vae/encoder_spatial.ncnn.*' `
    'h3/transformer/fl2va/fixed-modulations-bf16-steps50-video.bin'
```

如果要使用全部生成模式和所有类型的参考素材，请下载完整模型，约需 206 GB 磁盘空间。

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

文生视频（T2VA）和关键帧生视频（FL2VA）共用 `fl2va` 下的 DiT 模型。多模态参考生成（Ref2VA）使用 `ref2va` 下的 DiT 模型。如果输入包含音频，还需要音频 VAE 编码器。

### INT4 权重

W4A16 和 W4A8 共用同一套 ncnn Gemm 权重。本项目测试的模型使用 `18=401`，每 64 个权重共用一个 FP32 缩放因子。偏置、动态 Gemm 和明确指定为 FP32 的投影层保持原样。启用 W4A8 后，程序会在支持的 Gemm 层动态量化激活值。仅设置环境变量无法将 BF16 权重转换为 INT4。

| 网络 | INT4 Gemm 层数 | 打包后的权重文件大小（字节） |
| --- | ---: | ---: |
| 文本编码器 | 250 | 13,715,507,200 |
| T2VA 和 FL2VA | 313 | 11,294,911,524 |
| Ref2VA | 313 | 11,294,911,524 |

新建独立的 `model/h3-int4` 目录，按以下相对路径放入从魔搭社区下载的量化文件，保留随附的 `.MODIFIED.txt` 声明。每组权重包含同名的 `.param` 和 `.bin` 两个文件。

```text
model/h3-int4/
    text_encoder/text_encoder.ncnn.{param,bin}
    transformer/fl2va/transformer-core.ncnn.{param,bin}
    transformer/ref2va/transformer-core.ncnn.{param,bin}
```

按 `SHA256SUMS` 校验清单中列出的文件。再从[配套的基础模型](https://huggingface.co/nihui-szyl/h3-ncnn/tree/61c41b418728c618d89d8626f706f0144a2c3c4c/h3)中复制以下共用资源到 `model/h3-int4`，保持相对路径不变。

| 生成模式 | 需要从基础模型复制的共用文件 |
| --- | --- |
| 仅文生视频 | `processor/`、`text_encoder/embedding.bin`、`vae/decoder.ncnn.*`、`audio_vae/decoder.ncnn.*`、`transformer/fl2va/fixed-build/modulations.ncnn.*` |
| 全部模式 | `processor/`、`text_encoder/embedding.bin`、`vision/`、`vae/`、`audio_vae/`、`transformer/fl2va/fixed-build/` 和 `transformer/ref2va/fixed-build/` |

只做文生视频时，量化权重只需下载文本编码器和 `fl2va` 两组，可跳过 `ref2va`。即使已有[调制缓存](#调制缓存)，仍需保留 `fixed-build/`。

量化后，三个权重文件的总大小从 120.18 GiB 降至 33.81 GiB。支持全部生成模式还需要约 61.75 GiB 的共用资源。**请勿将完整的 BF16 模型下载到 INT4 目录**，否则会覆盖量化后的文件。

### 生成视频

#### BF16 文生视频

```powershell
.\run.ps1 -m model/h3 -t t2va -p 'A red ceramic teapot rotates on a table.' `
    -s '832,480' -f 124 -l 50 -r 42 -o teapot-bf16.webm
```

#### W4A8 文生视频

以下命令使用 [README 中的性能测试参数](README.md#文生视频性能)。要切换回 INT4 权重默认使用的 W4A16，请在启动程序前设置 `$env:NCNN_CUDA_GEMM_W4A8 = '0'`。这两种 INT4 模式都不要加 `--dit-precision fp16`。

```powershell
$env:NCNN_CUDA_GEMM_W4A8 = '1'
.\run.ps1 -m model/h3-int4 -t t2va -p 'A red ceramic teapot rotates on a table.' `
    -s '832,480' -f 124 -l 50 -r 42 --ram-budget 14336 --vram-budget 13952 `
    -o teapot-w4a8.webm
```

快速检查推理流程时，可将参数改为 `-s '256,256' -f 22 -l 3`。这会按标准采样时间表执行两次去噪。评估画质时请使用完整的采样时间表。

#### 首尾帧生视频

```powershell
.\run.ps1 -m model/h3 -t fl2va -i first.png --last-image last.png `
    -p 'The paper boat drifts across the pond. Water laps against the bank.' `
    -s '832,480' -f 56 -o boat.webm
```

生成较长的视频时，可以重复使用 `-i`，按顺序传入多个关键帧。每两个相邻的关键帧构成一段，每段都需要一个 `-f` 指定帧数。所有片段可以共用一个提示词，也可以按顺序为每段提供一个 `-p`。相邻片段共用交界处的那一帧。

#### 多模态参考生成

```powershell
.\run.ps1 -m model/h3 -t ref2va -i bell.png --reference-audio bell.wav `
    -p 'The brass bell in <Picture 1> swings gently and rings twice as in <Audio 1>.' `
    -s '832,480' -f 56 -o bell.webm
```

请将示例文件替换为自己的素材。使用 `--reference-video motion.webm` 可以传入参考视频。如果视频包含音轨，程序也会使用该音轨。

### 加速采样

T2VA 和 FL2VA 支持 `--accelerate 2`、`--accelerate 4` 和 `--accelerate 6`。数字表示实际执行的 DiT 前向计算次数。程序会自动选择适配器和对应的采样时间表，并将适配器强度设为 1。使用这些预设时，请省略 `-l`、`--lora` 和 `--lora-scale`。Ref2VA 需要使用与该模式兼容的专用适配器。

| DiT 步数 | 适配器权重 | 采样时间点数 | DiT 总耗时 | 完整生成耗时 |
| --- | --- | ---: | ---: | ---: |
| 2 | [pi-H3 2 步 VAE](https://huggingface.co/Lakonik/pi-H3/tree/dc5e89e06d898f014f705e6b1108fa5b25f3b396/pi_h3_2step_adapter) | 3 | 61.44 秒 | 164.97 秒 |
| 4 | [pi-H3 4 步 VAE](https://huggingface.co/Lakonik/pi-H3/tree/dc5e89e06d898f014f705e6b1108fa5b25f3b396/pi_h3_4step_adapter) | 5 | 110.46 秒 | 218.53 秒 |
| 6 | [Turbo V4 step 600 EMA](https://huggingface.co/larryvrh/MiniMax-H3-Turbo-Lora/blob/43a74557ac3f6539db8e0f2a959d03feb7a81480/minimax_h3_turbo_v4_step600_ema.safetensors) | 7 | 161.06 秒 | 268.49 秒 |

以上数据使用 RTX 4080 SUPER 和 W4A8，分辨率为 832 × 480，共 124 帧，随机种子为 42。表中的 6 步结果复用了调制缓存。首次运行 6 步预设共耗时 582.94 秒，其中 308.11 秒用于准备调制缓存。

将 `adapters/` 放在所选模型目录的同一级。使用 pi-H3 时，还需将[共享参数文件](https://huggingface.co/nihui-szyl/h3-ncnn/blob/61c41b418728c618d89d8626f706f0144a2c3c4c/h3/transformer/pi-h3.safetensors)放到所选模型目录下的 `transformer/` 中。请选择 VAE 版适配器，DWD 版需要额外的像素细化模型。

```text
model/
    h3-int4/transformer/pi-h3.safetensors
    adapters/
        pi_h3_2step_adapter/diffusion_pytorch_model.safetensors
        pi_h3_4step_adapter/diffusion_pytorch_model.safetensors
        minimax_h3_turbo_v4_step600_ema.safetensors
```

```powershell
$env:NCNN_CUDA_GEMM_W4A8 = '1'
.\run.ps1 -m model/h3-int4 -t t2va --accelerate 4 -s '832,480' -f 124 -r 42 `
    -p 'A red ceramic teapot rotates on a table.' --ram-budget 14336 --vram-budget 13312 -o teapot-4.webm
```

### LoRA 适配器

加载浮点权重时，程序会将 LoRA 更新合并到权重中。使用 W4A16 或 W4A8 时，程序保留打包后的 DiT 权重，在 GPU 上用 BF16 低秩矩阵计算 LoRA 的增量，以 FP32 精度累加到原始输出中。

```powershell
.\run.ps1 -m model/h3 -t t2va --lora adapter.safetensors --lora-scale 0.8 `
    -p 'A sailboat crosses a lake at sunrise.' -s '832,480' -f 56 -o sailboat.webm
```

可以重复使用 `--lora` 组合多个适配器，并按对应顺序用 `--lora-scale` 指定强度。pi-H3 预设需要模型目录中的 `transformer/pi-h3.safetensors`。请保留适配器原始文件名，以便程序识别对应的采样时间表。

### 离线融合 LoRA

同一适配器需要反复使用时，可以提前把增量合入 DiT 权重。指定一个**尚不存在的目录**，程序会单独写出 `transformer-core.ncnn.bin` 和 `manifest.txt`，保留原始模型。当前 H3 INT4 模型每套组合需要约 10.52 GiB 可用磁盘空间。

```powershell
$env:NCNN_CUDA_GEMM_W4A8 = '1'
.\run.ps1 -m model/h3-int4 --accelerate 2 --lora-base model/h3 --export-lora model/fused-pi2-w4
.\run.ps1 -m model/h3-int4 --accelerate 2 --fused-lora model/fused-pi2-w4 `
    -p 'A red ceramic teapot rotates on a table.' -s '832,480' -f 124 -o teapot.webm
```

导出期间请勿改动源权重或适配器文件。推理时请保持基础模型、DiT 类型、适配器文件、顺序和强度与导出时一致。原适配器仍用于选择采样时间表和生成调制参数，已融合的 DiT 投影会跳过运行时增量计算。导出 Ref2VA 权重时，指定 `-t ref2va` 和对应的 `--lora`。

**INT4 离线融合有损。** 对于打包的 H3 投影，程序读取原始 BF16 权重，在 FP32 下合入增量，再按 ncnn 的 INT4 minmax 格式（`18=401`）量化一次。用 `--lora-base` 指定对应的 BF16 模型，默认查找 INT4 模型目录同级的 `h3`。只有导出时需要这份 BF16 权重。直接导出浮点模型时请省略 `--lora-base`。更改权重后请重新导出到新目录。

量化可能丢失较小的增量。建议用同一种子检查画面与动作。省略 `--fused-lora` 即可继续使用运行时 BF16 低秩计算。

以上述 832×480、124 帧为例，两步融合版 DiT 权重占 10,772 MiB，规划器估计去噪阶段需要 13,130 MiB 显存。运行时 LoRA 还要额外存放 405 MiB 权重。在生成命令末尾加上 `--estimate-memory --dit-residency required --vram-budget 13312` 即可先检查预算。去掉 `--estimate-memory` 后执行推理，检查每一步是否都显示 `DiT streamed Gemm loads: 0`。

#### 浮点模型的 FP16 DiT 推理

以下两步融合需要额外约 37.4 GiB 磁盘空间，每组适配器只需导出一次。磁盘上的融合权重保留原始 BF16 格式。指定 `--dit-precision fp16` 后，DiT 内部的投影权重和激活使用 FP16，常驻层和流式加载层都生效。视频和音频潜变量的输入、输出投影保持 FP32。文本编码器保持 BF16，VAE 保持 FP32。16 GiB 显卡每步都需要从磁盘加载部分权重。

H3 的残差值可能超过 FP16 上限 65,504。FP16 路径将文本和多模态残差缩小至原来的 1/512，并将对应 RMSNorm 的 epsilon 同步乘以该比例的平方，保持归一化公式等价。此模式关闭 INT8 注意力。默认 BF16 和量化模式继续使用原有的算法分派。

```powershell
.\run.ps1 -m model/h3 --accelerate 2 --export-lora model/fused-pi2-float
.\run.ps1 -m model/h3 --accelerate 2 --fused-lora model/fused-pi2-float --dit-precision fp16 `
    --ram-budget 14336 --vram-budget 12288 -s '832,480' -f 124 -r 42 `
    -p 'A red ceramic teapot slowly rotates on a pale oak table in daylight.' -o teapot-fp16.webm
```

### 批量推理与常驻服务

每行写一组命令行字符串参数，保存为 UTF-8 JSONL 文件。每个任务都要单独指定 `-o`，路径不能重复。下面的命令生成两个独立视频。

```powershell
$env:NCNN_CUDA_GEMM_W4A8 = '1'
@'
["-p","A red ceramic teapot rotates on a table.","-r","42","-o","red.webm"]
["-p","A blue ceramic teapot in soft morning light.","-r","43","-o","blue.webm"]
'@ | Set-Content -Encoding utf8 shots.jsonl
.\run.ps1 --batch shots.jsonl -m model/h3-int4 --accelerate 2 -s '832,480' -f 124
```

程序会先编码整批输入，再加载一次 DiT，逐镜头去噪，最后统一解码并分别写出文件。中间结果保存在系统内存中，超过内存预算时请拆成较小的批次。批内的设备、模型、内存和显存预算、DiT 精度、常驻策略、适配器、步数设置及 DiT 类型必须一致。文生视频与关键帧生视频可以混合，Ref2VA 需单独成批。出错时该批停止，已写出的文件会保留。

也可以启动本地常驻进程。

```powershell
$env:PATH = "$env:CUDA_PATH\bin\x64;$env:CUDA_PATH\bin;$env:PATH"
.\build\src\ncnn_cuda_h3.exe --serve -m model/h3-int4 --accelerate 2 -s '832,480' -f 124
```

向标准输入每行发送一组 UTF-8 JSON 数组，二维数组表示一批任务。标准输出每行返回一条 JSON，含 `ok`、`seconds`、`outputs`、`error`。日志写入标准错误流。

```jsonl
["-p","A teapot.","-o","one.webm"]
[["-p","Clouds.","-o","two.webm"],["-p","Waves.","-o","three.webm"]]
"reset"
"quit"
```

常驻进程按顺序执行请求，可复用已配置的 LoRA 和最近一次纯文本编码结果（上限 16 MiB）。显存能同时容纳其他阶段时，才会跨请求保留 DiT。16 GB 显卡建议把多个镜头放在同一批里，共用一次 DiT 加载。原地替换模型文件时发送 `"reset"` 清理缓存。发送 `"quit"` 或关闭输入流结束服务。

### 调制缓存

使用 W4A8 标准文生视频时间表（`-t t2va -l 50`，无参考素材）时，可将配套缓存放在 `model/h3-int4/transformer/fl2va/fixed-modulations-bf16-steps50-none.bin`。文件名中的 BF16 指调制参数的存储精度。程序会核对 DiT 权重和 `fixed-build` 文件，因此不能直接用 BF16 模型的同名缓存替换 INT4 模型的缓存。

日志出现 `using portable BF16 modulation bank` 表示已命中模型目录中的缓存。此时会跳过调制参数的预计算，仍会执行全部 49 次 DiT 前向计算。更换提示词、种子或分辨率后可以继续复用。2、4、6 步加速预设使用不同的时间表，无法复用这份缓存。

如果模型目录中的缓存缺失或不匹配，程序会查找 `%TEMP%\ncnn_cuda_h3\banks`，仍未命中时自动生成本机缓存。若模型目录可写，可用以下命令单独生成可随模型复制的缓存，无需生成视频。

```powershell
.\run.ps1 -m model/h3-int4 -t t2va -l 50 --bake-modulations none
```

### 显存与内存规划

使用 `--estimate-memory` 可以在采样前查看内存和显存估算结果，程序输出结果后即退出。请使用与实际生成时相同的模型、提示词、分辨率、帧数和参考素材。

```powershell
$env:NCNN_CUDA_GEMM_W4A8 = '1'
.\run.ps1 -m model/h3-int4 -t t2va -p 'A red ceramic teapot rotates on a table.' `
    -s '1920,1088' -f 124 -l 50 -r 42 --estimate-memory --ram-budget 4096 --vram-budget 13952
```

下表是 RTX 4080 SUPER 上的**显存估算值**，按 75,904 行序列和已有的 BF16 调制缓存计算。各阶段依次执行，规划显存时取各阶段中的最大值，并为驱动和其他应用预留空间。

| 显存预算（MiB） | 文本编码器（MiB） | DiT（MiB） | 视频解码器（MiB） | 每次 DiT 前向计算传输的权重（MiB） |
| ---: | ---: | ---: | ---: | ---: |
| 13,952 | 13,942 | 13,935 | 11,550 | 6,533 |
| 12,288 | 12,254 | 12,281 | 11,550 | 8,187 |
| 8,192 | 8,176 | 9,698（超出预算） | 8,092 | 10,770 |

当显存预算为 13,952 MiB 且缺少调制缓存时，程序还需单独构建缓存，该阶段的显存峰值预计为 13,936 MiB。视频解码器需要约 3,361 MiB 系统内存，因此本例使用 `--ram-budget 3200` 会导致内存预算检查失败。

[内存规划器](src/memory_budget.cpp)会根据张量生命周期选择前馈网络分块大小。默认 `--dit-residency auto` 通过[按需展开 AdaLN 参数](src/dit_execution.cpp)，优先在整个去噪阶段保留全部 DiT 权重。空间不足时回退到按预算流式加载权重和每块最多 1,024 行的 AdaLN。`required` 要求 DiT 全常驻，预算不足时在推理前报错。`stream` 使用原有预算策略，显存足够时也可能全常驻。三种模式均保留完整注意力序列。每步日志中的 `DiT streamed Gemm loads: 0` 表示应用没有逐层重载权重，操作系统层面的显存换页不在此计数内。

### 命令行参数

运行 `.\run.ps1 -h` 查看可用参数。

| 参数 | 说明 |
| --- | --- |
| `-t TYPE` | 生成模式，可选 `t2va`（默认）、`fl2va` 或 `ref2va` |
| `-m DIR` | 模型目录，默认为 `model/h3` |
| `-p TEXT` | 整段视频或单个 FL2VA 片段的提示词 |
| `-o PATH` | 输出文件，默认为 `output.webm`。使用 `.mkv` 可输出无损视频 |
| `-s WIDTH,HEIGHT` | 输出宽高，均须为 32 的正整数倍，各自最大为 4096 |
| `-f N` | 每段帧数，默认 124。请求 6 至 345 帧时，程序向上取整到满足 `17n + 5` 的有效帧数，最小为 22 帧 |
| `-l N` | 采样时间点数，包含最后的零点，默认为 50 或由适配器预设决定 |
| `--accelerate N` | T2VA 或 FL2VA 的加速采样预设，实际执行 2、4 或 6 次 DiT 前向计算 |
| `-r N` | 采样随机种子，默认 42 |
| `-g 0` | 使用逻辑设备 0。启动前可设置 `CUDA_VISIBLE_DEVICES` 选择物理显卡 |
| `-i PATH`、`--last-image PATH` | 用 `-i` 依次传入关键帧或参考图，FL2VA 可用 `--last-image` 额外指定尾帧 |
| `--reference-video PATH` | Ref2VA 参考视频，支持 WebM 和 MKV |
| `--reference-audio PATH` | FL2VA 或 Ref2VA 参考音频，支持 WAV、WebM 和 MKV |
| `--reference-short-edge N` | Ref2VA 参考图的短边长度，默认 2048 像素 |
| `--reference-video-short-edge N` | Ref2VA 参考视频的短边长度，默认 768 像素 |
| `--lora PATH`、`--lora-scale VALUE` | LoRA 适配器文件和强度，默认强度为 1 |
| `--bake-modulations TYPE` | 生成指定类型的调制缓存后退出，可选 `none`、`video`、`audio` 或 `both` |
| `--export-lora DIR`、`--fused-lora DIR` | 导出或使用离线融合的 DiT 权重 |
| `--lora-base DIR` | 导出 INT4 权重所需的原始 BF16 模型，默认查找同级的 `h3` |
| `--dit-precision TYPE` | 浮点 DiT 可选 `bf16`（默认）或 `fp16` |
| `--dit-residency MODE` | 常驻策略，可选 `auto`、`required` 或 `stream` |
| `--batch FILE`、`--serve` | 执行 JSONL 批次或启动标准输入常驻服务 |
| `--ram-budget MiB`、`--vram-budget MiB` | 分别设置系统内存和显存预算，默认值 0 表示自动规划 |
| `--estimate-memory` | 输出内存和显存规划后退出 |
