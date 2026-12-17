# Tiled DiT inference

The CUDA runtime tiles AdaLN and the feed-forward networks (FFNs) by row in T2VA, FL2VA and Ref2VA. Attention still sees the entire sequence. Tiling is automatic and uses the existing ncnn layers, graph and quantization parameters. W4A16 and W4A8 share the same INT4 files.

## Estimate memory before generating a video

Run this from the repository root after [preparing INT4 weights](quantization.md). The command prints a memory plan and exits before inference.

```powershell
$env:NCNN_CUDA_GEMM_W4A8 = '1'
.\run.ps1 -m model/h3-int4 -t t2va -p 'A red ceramic teapot rotates on a table.' `
    -s '1920,1088' -f 124 -l 50 -r 42 --estimate-memory --ram-budget 4096 --vram-budget 13952
```

The following **estimates** use a 75,904-row sequence, an RTX 4080 SUPER and a cached BF16 modulation bank for the 50-point schedule. Each stage loads separately. Use the largest stage estimate instead of summing the columns.

| VRAM budget (MiB) | Text encoder (MiB) | DiT (MiB) | Video decoder (MiB) | Weights streamed per DiT forward (MiB) | Plan |
| ---: | ---: | ---: | ---: | ---: | --- |
| 13,952 | 13,942 | 13,935 | 11,550 | 6,533 | Fits |
| 12,288 | 12,254 | 12,281 | 11,550 | 8,187 | Fits |
| 8,192 | 8,176 | 9,698 | 8,092 | 10,770 | DiT exceeds budget |

With a 13,952 MiB budget, building a missing modulation bank adds a separate stage estimated at 13,936 MiB of VRAM. The video decoder needs about 3,361 MiB of host RAM, so `--ram-budget 3200` fails the RAM check even if the GPU plan fits.

These numbers describe the planner. A full 1920 × 1088 generation has yet to be measured. See the [832 × 480 benchmark](../README.md#text-to-video-benchmark) for an end-to-end run.

## How the runtime chooses tiles

1. The [graph executor](../src/dit_execution.cpp) checks the inputs, outputs and consumers of each region in parameter-file order. Each DiT core has 50 AdaLN regions and 52 FFNs, including two text refinement blocks.
2. The [memory estimator](../src/dit_memory.cpp) tracks tensor shapes, data types, aliases and last uses. It counts temporary storage while its layer runs and reserves another 1,280 MiB for CUDA handles and allocation overhead. The log's `live peak` already includes the scratch space. The AdaLN, FFN and quantization figures overlap.
3. The [planner](../src/memory_budget.cpp) considers the full FFN and tiles of 32,768, 16,384, 8,192, 4,096, 2,048 and 1,024 rows. It rejects shapes that exceed CUDA's 2D element limit. It chooses a plan that fits every segment, minimizes weight uploads per forward and favors larger tiles on ties. Without an explicit budget it uses available CUDA memory.
4. The [weight reader](../src/weight_stream.cpp) prepares both FFN projections before the tile loop. Resident weights stay in place. Streamed projections remain available until all tiles in the region have been submitted, so the plan accounts for both at once.
5. The [tile executor](../src/tile_compute.cpp) writes six AdaLN outputs in batches of up to 1,024 rows. Each FFN tile runs Gemm, Slice, Swish, multiplication and the down projection. Swish runs in place and multiplication can reuse the up-projection buffer. The last tile processes only the remaining rows.
6. The [model loader](../src/models.cpp) shares one stream-ordered CUDA memory pool between DiT outputs and workspaces. Its release threshold is at most 1 GiB. Unloading the DiT releases the pool. Driver allocations, fragmentation and other processes can still affect the measured peak.

## Regression tests

```powershell
.\build.ps1 -Arch 89 -Jobs 8
$env:PATH = "$env:CUDA_PATH\bin\x64;$env:CUDA_PATH\bin;$env:PATH"
$env:NCNN_CUDA_GEMM_W4A8 = '1'
ctest --test-dir build --output-on-failure
.\build\h3_test_dit_compare.exe model/h3-int4
.\build\h3_test_dit_compare.exe model/h3-int4 --long
compute-sanitizer --tool memcheck --error-exitcode 17 .\build\h3_test_tiles.exe
```

| Test | Scope and recorded result |
| --- | --- |
| [Tile tests](../tests/tiles.cpp) | Full and partial tiles, BF16, W4A16, W4A8, and resident and streamed weights. |
| [Memory plans](../tests/dit_plan.cpp) | With both local model sets, CTest checks seven plans. At 1280 × 736 and 124 frames, 13 GiB and 32 GiB budgets select 16,384 and 34,464 FFN rows respectively. |
| [DiT comparison](../tests/dit_compare.cpp) | A full forward with real W4A8 weights and deterministic input uses 1,086 rows, 512-row FFN tiles and 26 streamed layers. All 96,768 video and 2,368 audio values matched the original ncnn extractor. |
| `--long` | At 75,904 rows, the first and last rows of each tile matched the original extractor for the first AdaLN and first main FFN. This checks two regions with 1,024-row AdaLN and 32,768-row FFN tiles. |
