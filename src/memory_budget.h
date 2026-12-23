// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "h3_config.h"
#include "shape_memory.h"

#include <array>
#include <cstdint>
#include <memory>
#include <set>
#include <string>
#include <vector>

namespace h3
{
constexpr int kAdaLNTileRows = 1024;
class Lora;
// Stream retains the original budget-based paging policy for A/B tests.
enum class DitResidency
{
    Auto,
    Required,
    Stream
};

enum class Component
{
    Vision,
    Text,
    VideoEncoder,
    TemporalVideoEncoder,
    VideoDecoder,
    AudioEncoder,
    AudioDecoder,
    TransformerCore,
    ReferenceTransformerCore,
    Modulations,
    ReferenceModulations,
    Count
};

struct StageMemory
{
    bool used = false;
    bool fp16 = false;
    uint64_t resident = 0;
    uint64_t workspace = 0;
    uint64_t stream_bytes = 0;
    uint64_t largest_layer = 0;
    uint64_t host = 0;
    WeightSpans streamed;
    std::set<std::string> native_bf16;
    size_t w8a8 = 0;
    size_t int4 = 0;
    uint64_t adapter_bytes = 0;
    uint64_t adapter_scratch = 0;
    // A nonzero entry is the length of an independently row-tiled region.
    std::vector<unsigned char> tile_lengths;
    bool deferred_adaln = false;
    int ffn_rows = 0;
    uint64_t live_peak = 0, ffn_peak = 0, adaln_peak = 0, quant_scratch = 0;
    std::string peak_layer;
};

struct MemoryPlan
{
    std::array<StageMemory, static_cast<size_t>(Component::Count)> stages;
    uint64_t ram_budget = 0;
    uint64_t vram_budget = 0;
    DitResidency dit_residency = DitResidency::Auto;
    bool feasible = true;
    std::string failure;
};

struct MemoryReference
{
    int width = 0;
    int height = 0;
    int frames = 0;
    int samples = 0;
};

struct MemoryWorkload
{
    int width = 0;
    int height = 0;
    int frames = 0;
    int audio_frames = 0;
    int text_rows = 0;
    int vision_patches = 0;
    int max_vision_patches = 0;
    uint64_t resized_vision_bytes = 0;
    uint64_t preprocessing_peak = 0;
    uint64_t base_ram = 0;
    int steps = 0;
    const Lora* lora = nullptr;
    int modulation_rows = 0;
    std::vector<int> modulation_step_rows;
    bool prepare_modulations = false;
    bool pi_modulations = false;
    bool cached_text = false;
    bool ref2va = false;
    bool lossless = false;
    std::vector<MemoryReference> references;
};

const char* model_path(Component component);
bool model_bf16(Component component);
MemoryPlan plan_memory(std::string& error, const std::string& model, int device,
    const std::vector<MemoryWorkload>& workloads, uint64_t ram_budget, uint64_t vram_budget, bool estimate,
    DitResidency residency = DitResidency::Auto, uint64_t reused_vram = 0);
void print_memory_plan(const MemoryPlan& plan, bool estimate);
}
