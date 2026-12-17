# MiniMax-H3 INT4 weights for CUDA

Convert the BF16 ncnn model once, then choose W4A16 or W4A8 at runtime. The [converter](../tools/quantize_h3.cpp) uses the [Tencent/ncnn DiT quantizer](https://github.com/Tencent/ncnn/blob/af910b3265b9b57067e6a29fd79c07a702964e4c/tools/quantize/ncnndit_quant.h) on the CPU. It processes one Gemm at a time and writes standard ncnn weights with `18=401` (4 bits, groups of 64, min-max scaling, no rotation). Biases, dynamic Gemms and explicit FP32 projections stay unchanged.

## Build the converter

Open Visual Studio's **Developer PowerShell** with the x64 C++ toolchain active. Run the commands from the repository root with Git, CMake, Ninja and Python 3 on `PATH`. The CPU build is separate from the [CUDA application](../README.md).

```powershell
git clone --filter=blob:none --no-checkout https://github.com/Tencent/ncnn.git build\ncnn-cpu
git -C build\ncnn-cpu checkout --detach af910b3265b9b57067e6a29fd79c07a702964e4c
cmake -S build\ncnn-cpu -B build\cpu -G Ninja -DCMAKE_BUILD_TYPE=Release `
    -DNCNN_VULKAN=OFF -DNCNN_SHARED_LIB=OFF -DNCNN_OPENMP=ON `
    -DNCNN_BF16=ON -DNCNN_WEIGHT_QUANT=ON -DNCNN_BUILD_TOOLS=OFF `
    -DNCNN_BUILD_EXAMPLES=OFF -DNCNN_BUILD_BENCHMARK=OFF
cmake --build build\cpu --target ncnn --parallel 8
cl.exe /nologo /std:c++17 /O2 /EHsc /MD /openmp /utf-8 `
    /Isrc /Ibuild\ncnn-cpu\src /Ibuild\cpu\src /Ibuild\ncnn-cpu\tools\quantize `
    /Fobuild\cpu\ /Febuild\quantize_h3.exe `
    tools\quantize_h3.cpp src\shape_memory.cpp build\cpu\src\ncnn.lib
```

## Convert the full model

The [preparation script](../tools/prepare_h3_int4.py) needs the complete [H3 model directory](https://huggingface.co/nihui-szyl/h3-ncnn/tree/main/h3), including the vision encoder, both DiT cores and both `fixed-build` directories. If you already have the full model in `model\h3`, skip the Hugging Face CLI download.

```powershell
hf download nihui-szyl/h3-ncnn --local-dir model --include 'h3/*'
python tools\prepare_h3_int4.py build\quantize_h3.exe model\h3 model\h3-int4 --threads 10
```

Use a new destination on the same NTFS volume. Allow at least 34 GiB of additional space for the converted weights. The script hard-links unchanged files of 1 MiB or larger. **Treat shared files as read-only** because editing one affects both models. For a retry, choose another new directory.

Check the three `Converted` lines against the validated H3 export.

| Network | Converted Gemms | Output weight bytes |
| --- | ---: | ---: |
| T2VA / FL2VA DiT | 313 | 11,294,911,524 |
| Text encoder | 250 | 13,715,507,200 |
| Ref2VA DiT | 313 | 11,294,911,524 |

These three files went from 120.18 GiB to 33.81 GiB across 876 Gemms. The remaining shared assets account for about 61.75 GiB.

## Select the activation precision

After building the CUDA application, set the variable before launching each process. Both examples use the same INT4 directory and run two DiT evaluations for a quick check.

```powershell
$env:NCNN_CUDA_GEMM_W4A8 = '0'  # W4A16 (default)
.\run.ps1 -m model\h3-int4 -p 'A red teapot' -s '256,256' -f 22 -l 3 -r 42 -o w4a16.webm

$env:NCNN_CUDA_GEMM_W4A8 = '1'  # W4A8
.\run.ps1 -m model\h3-int4 -p 'A red teapot' -s '256,256' -f 22 -l 3 -r 42 -o w4a8.webm
```

The first run may build a BF16 modulation cache. Use the original `model\h3` directory for LoRA adapters, which require floating-point weights.
