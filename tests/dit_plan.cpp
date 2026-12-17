// SPDX-License-Identifier: Apache-2.0
#include "dit_memory.h"
#include "memory_budget.h"
#include "scheduler.h"

#include <algorithm>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace
{
using namespace h3;

#define CHECK(expr) do { if (!(expr)) { \
    std::fprintf(stderr, "DiT planner test failed at line %d: %s\n", __LINE__, #expr); return false; \
} } while (false)

bool plan(const char* model, int width, int height, int text_rows, int budget, StageMemory& stage,
    bool reference = false, bool feasible = true)
{
    MemoryWorkload work;
    work.width = width;
    work.height = height;
    work.frames = 124;
    work.audio_frames = audio_latent_frames(work.frames);
    work.text_rows = text_rows;
    work.steps = 50;
    work.ref2va = reference;
    if (reference)
        work.references.push_back({64, 64, 22, 801}); // 7 latent frames x 4 patches, 2 stereo hops

    // Query model metadata only. Explicit budgets and device -1 make the
    // admission decision independent of free VRAM and other GPU processes.
    std::string error;
    const auto vram = static_cast<uint64_t>(budget) * kMiB;
    const auto p = plan_memory(error, model, -1, {work}, 4096 * kMiB, vram, true);
    if (!error.empty()) std::fprintf(stderr, "%s\n", error.c_str());
    if (p.feasible != feasible) print_memory_plan(p, true);
    CHECK(error.empty() && p.feasible == feasible && p.failure.empty() == feasible);
    const auto component = reference ? Component::ReferenceTransformerCore : Component::TransformerCore;
    stage = p.stages[size_t(component)];
    CHECK(stage.used && stage.ffn_rows > 0 && !stage.peak_layer.empty());
    CHECK(stage.workspace >= stage.live_peak && stage.live_peak >= stage.adaln_peak && stage.live_peak >= stage.ffn_peak);
    CHECK(stage.adaln_peak && stage.ffn_peak && stage.host <= 4096 * kMiB);
    CHECK((stage.workspace + stage.resident + stage.largest_layer <= vram) == feasible);
    CHECK(std::count(stage.tile_lengths.begin(), stage.tile_lengths.end(), 2) == kDiTBlocks);
    CHECK(std::count(stage.tile_lengths.begin(), stage.tile_lengths.end(), 5) == kDiTBlocks + 2);
    if (reference)
    {
        CHECK(!p.stages[size_t(Component::TransformerCore)].used);
        CHECK(p.stages[size_t(Component::TemporalVideoEncoder)].used && p.stages[size_t(Component::AudioEncoder)].used);
    }
    std::printf("%dx%d text=%d ref=%d VRAM=%d MiB FFN=%d peak=%.2f MiB at %s\n",
        width, height, text_rows, reference, budget, stage.ffn_rows, double(stage.live_peak) / kMiB,
        stage.peak_layer.c_str());
    return true;
}

bool large(const StageMemory& stage, uint64_t rows, bool packed)
{
    CHECK(rows * 6 * kDiTWidth > INT_MAX && rows * 2 * kDiTFfnWidth > INT_MAX);
    CHECK(kAdaLNTileRows == 1024 && kAdaLNTileRows <= INT_MAX / (6 * kDiTWidth));
    CHECK(stage.ffn_rows <= INT_MAX / (2 * kDiTFfnWidth));
    CHECK(stage.adaln_peak >= rows * 6 * kDiTWidth * 2);
    CHECK(stage.live_peak >= rows * 4 * kDiTHeadWidth * kDiTHeads * 2); // Q, K, V and output
    CHECK(stage.streamed.count("s6_gemm_4") && stage.streamed.count("s6_gemm_5"));
    // Both matrix payloads must fit at the same time during the FFN loop.
    constexpr uint64_t elements = 3ull * kDiTWidth * kDiTFfnWidth;
    CHECK(stage.largest_layer == (packed ? elements / 2 + elements / 64 * 4 : elements * 2));
    if (packed)
    {
        // Official 18=401 layout. The largest A8 buffer is either a full
        // attention output projection or a single FFN down-projection tile.
        const uint64_t attention = kDiTHeads * kDiTHeadWidth;
        const auto quant = [](uint64_t m, uint64_t k) { return m * (k + 4 * (k / 64)); };
        CHECK(stage.int4 == 313);
        const auto ffn = quant(static_cast<uint64_t>(stage.ffn_rows), kDiTFfnWidth);
        CHECK(stage.quant_scratch == std::max(quant(rows, attention), ffn));
        CHECK(stage.quant_scratch < quant(rows, kDiTFfnWidth));
    }
    else
        CHECK(!stage.int4 && !stage.quant_scratch);
    return true;
}

bool run(const char* packed, const char* original)
{
    StageMemory full, short_prompt, bf16, reference, rejected;
    CHECK(plan(packed, 1920, 1088, 10, 13952, full) && large(full, 75904, true));
    CHECK(plan(packed, 1920, 1088, 4, 13952, short_prompt) && large(short_prompt, 75898, true));
    CHECK(short_prompt.live_peak < full.live_peak);
    CHECK(plan(original, 1920, 1088, 10, 13952, bf16) && large(bf16, 75904, false));
    CHECK(plan(packed, 1920, 1088, 10, 13952, reference, true) && large(reference, 75904 + 28 + 4, true));
    CHECK(plan(packed, 1920, 1088, 10, 8192, rejected, false, false));

    // Disable each region in isolation. Both original matrices exceed the
    // CudaMat element limit even with unlimited VRAM.
    std::string error;
    auto graph = read_memory_graph(error, std::string(packed) + "/transformer/fl2va/transformer-core.ncnn.param");
    CHECK(graph && error.empty());
    constexpr unsigned char regions[] = {2, 5};
    for (const auto length : regions)
    {
        auto mask = full.tile_lengths;
        std::replace(mask.begin(), mask.end(), length, static_cast<unsigned char>(0));
        error.clear();
        estimate_dit_memory(error, *graph, mask, 75904, 10, full.ffn_rows, true, 414);
        CHECK(error.find(length == 2 ? "adaln_00_expanded" : "s6_gemm_4") != std::string::npos);
    }

    StageMemory small, roomy;
    CHECK(plan(packed, 1280, 736, 10, 13 * 1024, small));
    CHECK(plan(packed, 1280, 736, 10, 32 * 1024, roomy));
    CHECK(small.ffn_rows < roomy.ffn_rows && roomy.ffn_rows == 34464);
    CHECK(small.live_peak < roomy.live_peak && small.stream_bytes > 0);
    CHECK(roomy.streamed.empty() && !roomy.largest_layer && small.resident + small.stream_bytes == roomy.resident);
    return true;
}
}

int main(int argc, char** argv)
{
    const char* mode = std::getenv("NCNN_CUDA_GEMM_W4A8");
    if (argc != 3 || !mode || std::strcmp(mode, "1") != 0)
    {
        std::fprintf(stderr, "Usage: h3_test_dit_plan model/h3-int4 model/h3 with NCNN_CUDA_GEMM_W4A8=1\n");
        return 1;
    }
    return run(argv[1], argv[2]) ? 0 : 1;
}
