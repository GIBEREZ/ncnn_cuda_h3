// SPDX-License-Identifier: Apache-2.0
#include "memory_budget.h"
#include "dit_execution.h"
#include "dit_memory.h"
#include "runtime.h"
#include "scheduler.h"
#include "lora.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <climits>
#include <tuple>

namespace h3
{
namespace
{
constexpr uint64_t cuda_reserve = 1280 * kMiB;
struct TokenLayout
{
    uint64_t rows, text, audio;
};
struct Candidate
{
    std::string name;
    uint64_t bytes;
    // Both streamed FFN projections must be present during a tile loop.
    size_t group;
};

void place_weights(StageMemory& stage, const WeightSpans& spans, const std::vector<Candidate>& candidates,
    uint64_t budget)
{
    std::map<size_t, uint64_t> pinned;
    for (const auto& c : candidates)
    {
        if (stage.resident + stage.workspace + stage.largest_layer <= budget) break;
        auto& group_bytes = pinned[c.group];
        group_bytes += c.bytes;
        stage.largest_layer = std::max(stage.largest_layer, group_bytes);
        stage.resident -= c.bytes;
        stage.stream_bytes += c.bytes;
        stage.streamed.emplace(c.name, spans.at(c.name));
        stage.native_bf16.erase(c.name);
    }
}

bool select_dit_plan(std::string& error, StageMemory& stage, const MemoryGraph& graph,
    const std::vector<TokenLayout>& layouts, const WeightSpans& spans, const std::vector<Candidate>& candidates,
    uint64_t budget, bool w4a8, DitResidency residency)
{
    uint64_t max_rows = 0;
    for (const auto& layout : layouts) max_rows = std::max(max_rows, layout.rows);
    if (!max_rows || max_rows > INT_MAX / (2 * kDiTWidth))
    {
        error = "DiT final modulation exceeds the CUDA tensor limit; reduce frames or resolution";
        return false;
    }
    // Only row-local operators can be tiled. The full attention sequence and
    // the final modulation still have to fit. Never request an oversized Gemm.
    std::set<int, std::greater<int>> caps { 32768, 16384, 8192, 4096, 2048, 1024 };
    if (max_rows <= INT_MAX / (2 * kDiTFfnWidth)) caps.insert(int(max_rows));
    StageMemory best;
    const auto rank = [budget](const StageMemory& s) {
        const uint64_t need = s.resident + s.workspace + s.largest_layer;
        // First fit. Then minimize PCIe/disk traffic. Prefer fewer dispatches
        // if two candidates have the same residency.
        return std::make_tuple(need > budget ? need - budget : 0, s.stream_bytes, -s.ffn_rows);
    };
    // Try to keep every projection on the GPU before considering paging.
    // The six full AdaLN outputs would overlap with attention. Producing them
    // on demand lets the peak fall without reducing the CUDA safety reserve.
    // Legacy streaming is left intact when the model still cannot fit.
    const auto search = [&](bool deferred)
    {
        for (int cap : caps)
        {
            if (uint64_t(cap) > max_rows)
                continue;
            auto trial = stage;
            trial.ffn_rows = cap;
            trial.deferred_adaln = deferred;
            for (const auto& layout : layouts)
            {
                const auto usage = estimate_dit_memory(
                    error, graph, stage.tile_lengths, layout.rows, layout.text, cap, w4a8, layout.audio, deferred);
                if (!error.empty())
                    return false;
                if (usage.peak > trial.live_peak)
                {
                    trial.live_peak = usage.peak;
                    trial.peak_layer = usage.peak_layer;
                }
                trial.ffn_peak = std::max(trial.ffn_peak, usage.ffn_peak);
                trial.adaln_peak = std::max(trial.adaln_peak, usage.adaln_peak);
                trial.quant_scratch = std::max(trial.quant_scratch, usage.quant_scratch);
            }
            trial.workspace = cuda_reserve + trial.live_peak + trial.adapter_scratch;
            if (!deferred)
                place_weights(trial, spans, candidates, budget);
            if (!best.ffn_rows || rank(trial) < rank(best))
                best = std::move(trial);
            if (best.streamed.empty() && best.workspace + best.resident <= budget)
                break;
        }
        return true;
    };
    if (residency != DitResidency::Stream && !search(true))
        return false;
    if (residency != DitResidency::Required && (!best.ffn_rows || best.workspace + best.resident > budget))
    {
        best = {};
        if (!search(false))
            return false;
    }
    stage = std::move(best);
    return true;
}
}

// DiT replays blob lifetimes. Other stages retain their component-specific
// estimates. All stages include a reserve for CUDA handles and allocator slack.
MemoryPlan plan_memory(std::string& error, const std::string& model, int device,
    const std::vector<MemoryWorkload>& workloads, uint64_t ram_budget, uint64_t vram_budget, bool estimate,
    DitResidency residency, uint64_t reused_vram)
{
    MemoryPlan plan;
    plan.dit_residency = residency;
    const auto mem = query_memory(error, device);
    if (!error.empty()) return {};
    const uint64_t free_ram = mem.ram_available + mem.process_resident;
    plan.ram_budget = ram_budget ? (estimate ? ram_budget : std::min(ram_budget, free_ram)) : free_ram;
    // A previously loaded, reusable DiT is already excluded by cudaMemGetInfo.
    // Charge its bytes once in the plan. The session controls coexistence with
    // other stages and releases the cached net when the combined peak cannot fit.
    const uint64_t free_vram = mem.vram_available + reused_vram;
    plan.vram_budget = vram_budget ? (estimate ? vram_budget : std::min(vram_budget, free_vram)) : free_vram;

    const char* mode = std::getenv("NCNN_CUDA_GEMM_W4A8");
    const bool w4a8 = mode && std::strcmp(mode, "1") == 0;
    std::array<uint64_t, size_t(Component::Count)> projection_rows {};
    std::array<std::vector<TokenLayout>, size_t(Component::Count)> layouts;
    const auto use = [&](Component c, uint64_t temporary, uint64_t host = 0, uint64_t rows = 0) {
        auto& stage = plan.stages[size_t(c)];
        stage.used = true;
        stage.workspace = std::max(stage.workspace, cuda_reserve + temporary);
        stage.host = std::max(stage.host, host);
        projection_rows[size_t(c)] = std::max(projection_rows[size_t(c)], rows);
    };
    uint64_t base = 0, retained = 0;
    const Lora* lora = nullptr;
    for (const auto& w : workloads)
    {
        lora = w.lora;
        base = std::max(base, std::max(w.preprocessing_peak, w.base_ram));
        if (w.prepare_modulations && !w.pi_modulations)
            use(w.ref2va ? Component::ReferenceModulations : Component::Modulations, 128 * kMiB, 0, w.modulation_rows);
        if (!w.frames) continue;
        const uint64_t pixels = uint64_t(w.width) * w.height;
        const uint64_t video = pixels / 1024 * video_latent_frames(w.frames);
        const uint64_t text = w.text_rows;
        uint64_t audio = 2 * w.audio_frames;
        uint64_t rows = text + video;
        for (const auto& r : w.references)
        {
            if (r.frames)
            {
                // Match encode_video(), including the two-latent tail.
                const int aligned = std::max(1, (r.frames - kVaeTailFrames) / kVaeClipFrames)
                    * kVaeClipFrames + kVaeTailFrames;
                const int chunks = (std::min(r.frames, aligned) + kVaeClipFrames - 1) / kVaeClipFrames;
                const uint64_t d = r.frames == 1 ? 1 : (chunks - 1) * kVaeClipLatents + kVaeTailLatents;
                rows += uint64_t(r.width) * r.height / 1024 * d;
                use(r.frames == 1 ? Component::VideoEncoder : Component::TemporalVideoEncoder, 1024 * kMiB);
            }
            if (r.samples)
            {
                audio += 2 * ((uint64_t(r.samples) + 799) / 800);
                use(Component::AudioEncoder, 512 * kMiB, 0, (uint64_t(r.samples) + 799) / 800);
            }
        }
        if (w.max_vision_patches)
            use(Component::Vision, uint64_t(w.max_vision_patches) * 160 * 1024, w.resized_vision_bytes, w.max_vision_patches);
        if (!w.cached_text)
            use(Component::Text, text * 256 * 1024 + text * text * 4, text * 5120 * 20 + text * text * 4, text);
        rows += audio;
        const auto dit = w.ref2va ? Component::ReferenceTransformerCore : Component::TransformerCore;
        auto& shapes = layouts[size_t(dit)];
        if (std::none_of(shapes.begin(), shapes.end(),
                [&](const TokenLayout& s) { return s.rows == rows && s.text == text && s.audio == audio; }))
            shapes.push_back({ rows, text, audio });
        use(dit, 0, 0, rows);
        use(Component::AudioDecoder, uint64_t(w.audio_frames) * 2 * kMiB, 0, w.audio_frames);
        use(Component::VideoDecoder, 1024 * kMiB, pixels * 28 * 3 * 4 * 4);
        // Vision produces four FP32 tensors at one quarter of the patch
        // count. Text conditioning replaces them one clip at a time.
        const auto features = uint64_t(w.vision_patches) / 4 * 4 * 5120 * sizeof(float);
        const auto waveform = uint64_t(w.audio_frames) * 2 * kAudioHop * sizeof(float);
        retained += std::max<uint64_t>(features, text * 5120 * sizeof(float))
            + rows * 4 * kVideoLatentChannels * sizeof(float) + waveform;
    }

    for (size_t i = 0; i < plan.stages.size(); ++i)
    {
        auto& stage = plan.stages[i];
        if (!stage.used) continue;
        const auto component = static_cast<Component>(i);
        const std::string path = model + "/" + model_path(component);
        auto graph = read_memory_graph(error, path + ".ncnn.param");
        if (!graph) return {};
        WeightSpans spans;
        const auto bin = path + ".ncnn.bin";
        inspect_weight_storage(error, lora ? lora->weight_path(component, bin) : bin, *graph, &spans);
        if (!error.empty()) return {};
        const bool dit = !layouts[i].empty();
        if (dit)
        {
            stage.tile_lengths = find_dit_tiles(error, *graph);
            if (!error.empty()) return {};
            if (std::count(stage.tile_lengths.begin(), stage.tile_lengths.end(), 2) != kDiTBlocks
                || std::count(stage.tile_lengths.begin(), stage.tile_lengths.end(), 5) != kDiTBlocks + 2)
            {
                error = "unsupported DiT graph: expected 50 AdaLN and 52 FFN regions in " + path;
                return {};
            }
        }
        std::vector<Candidate> candidates;
        uint64_t staging = 0, activation_scratch = 0;
        for (size_t jnode = 0; jnode < graph->nodes.size(); ++jnode)
        {
            const auto& node = graph->nodes[jnode];
            const auto it = spans.find(node.name);
            if (it == spans.end()) continue;
            const auto& weights = it->second;
            uint64_t bytes = 0;
            const bool constant_b = node.type == "Gemm" && node.integer(error, 5) && !node.integer(error, 4);
            const bool bf16 = constant_b && model_bf16(component) && !(node.integer(error, 31) & 4);
            if (bf16 && weights.front().tag == 0x01348b83u && weights.front().elements % 2 == 0)
                stage.native_bf16.insert(node.name);
            if (constant_b && weights.front().tag == 0xd4b38u)
                ++stage.w8a8;
            if (weights.front().packed_int4)
            {
                ++stage.int4;
                const uint64_t n = node.integer(error, 8), k = node.integer(error, 9);
                if (lora && dit)
                {
                    const uint64_t rank = lora->residual_rank(component, node.name);
                    // The low-rank factors stay on the device even when the
                    // corresponding INT4 base projection streams per forward.
                    stage.adapter_bytes += 2 * rank * (n + k);
                    stage.adapter_scratch = std::max(stage.adapter_scratch, 2 * projection_rows[i] * rank);
                }
                bytes = n * ((k + 1) / 2);
                // Bias, block divisors and optional input multipliers are FP32 on CUDA.
                for (size_t j = 1; j < weights.size(); ++j)
                    bytes += weights[j].elements * 4;
                // Resident ModelBin can temporarily hold both the packed file
                // buffer and its Mat. No dense FP32 version of B is materialized.
                staging = std::max(staging, 2 * bytes);
                if (w4a8 && !dit)
                {
                    const auto group = 32u << (node.integer(error, 18) % 10);
                    const auto groups = (k + group - 1) / group;
                    activation_scratch = std::max(activation_scratch, projection_rows[i] * (k + 4 * groups));
                }
            }
            else
            {
                for (const auto& tensor : weights)
                {
                    const bool matrix = &tensor == &weights.front();
                    const auto item = tensor.tag == 0xd4b38u ? 1 : (bf16 && matrix ? 2 : 4);
                    bytes += tensor.elements * item;
                    staging = std::max(staging, tensor.elements * 4 + tensor.bytes * 2);
                }
            }
            stage.resident += bytes;
            if (constant_b)
            {
                const bool down = dit && jnode >= 4 && stage.tile_lengths[jnode - 4] == 5;
                candidates.push_back({node.name, bytes, down ? jnode - 4 : jnode});
            }
        }
        if (!error.empty()) return {};
        stage.resident += stage.adapter_bytes;
        stage.workspace += activation_scratch;
        stage.host += base + retained + staging + (lora ? lora->loading_workspace(component) : 0);
        // Page the largest projections first. Group accounting reserves both
        // FFN projections whenever both are streamed.
        std::stable_sort(candidates.begin(), candidates.end(), [](const Candidate& a, const Candidate& b) {
            return a.bytes > b.bytes;
        });
        if (dit)
        {
            if (!select_dit_plan(
                    error, stage, *graph, layouts[i], spans, candidates, plan.vram_budget, w4a8, residency))
                return {};
            if (residency == DitResidency::Required && stage.resident + stage.workspace > plan.vram_budget)
            {
                plan.feasible = false;
                plan.failure = "full DiT residency requires "
                    + std::to_string((stage.resident + stage.workspace + kMiB - 1) / kMiB) + " MiB VRAM, budget "
                    + std::to_string(plan.vram_budget / kMiB)
                    + " MiB; use auto residency or reduce dimensions or frames";
            }
        }
        else
            place_weights(stage, spans, candidates, plan.vram_budget);
        if (stage.resident + stage.workspace + stage.largest_layer > plan.vram_budget || stage.host > plan.ram_budget)
        {
            plan.feasible = false;
            if (plan.failure.empty())
                plan.failure = std::string(model_path(component)) + " estimated "
                    + (stage.host > plan.ram_budget ? "RAM" : "VRAM")
                    + " exceeds budget; reduce dimensions, frames or reference size";
        }
    }
    return plan;
}

void print_memory_plan(const MemoryPlan& plan, bool)
{
    std::fprintf(stderr, "CUDA estimates (MiB), RAM budget %llu, VRAM budget %llu\n",
        (unsigned long long)(plan.ram_budget / kMiB), (unsigned long long)(plan.vram_budget / kMiB));
    for (size_t i = 0; i < plan.stages.size(); ++i)
    {
        const auto& s = plan.stages[i];
        if (!s.used) continue;
        const auto mib = [](uint64_t x) { return (unsigned long long)((x + kMiB - 1) / kMiB); };
        std::fprintf(stderr, "  %-36s RAM ~%llu, VRAM ~%llu (resident %llu, workspace %llu, staging %llu), stream %llu in %zu layers, W8A8 %zu, INT4 %zu\n",
            model_path(static_cast<Component>(i)), mib(s.host), mib(s.resident + s.workspace + s.largest_layer),
            mib(s.resident), mib(s.workspace), mib(s.largest_layer), mib(s.stream_bytes), s.streamed.size(), s.w8a8, s.int4);
        if (s.adapter_bytes)
            std::fprintf(stderr, "    INT4 LoRA: %llu MiB resident BF16 factors, %llu MiB scratch\n",
                mib(s.adapter_bytes), mib(s.adapter_scratch));
        if (s.ffn_rows)
        {
            const auto policy = plan.dit_residency == DitResidency::Required ? "required"
                : plan.dit_residency == DitResidency::Auto                   ? "auto"
                                                                             : "stream";
            const auto placement = s.resident + s.workspace + s.largest_layer > plan.vram_budget ? "over budget"
                : s.streamed.empty()                                                             ? "full"
                                                                                                 : "paged";
            std::fprintf(stderr, "    DiT residency: %s (%s), total weights %llu MiB\n", placement, policy,
                mib(s.resident + s.stream_bytes));
            std::fprintf(stderr,
                "    DiT rows per tile: AdaLN %s, FFN %d; live peak %llu MiB at %s "
                "(AdaLN %llu, FFN %llu, max quant scratch %llu included), reserve %llu MiB\n",
                s.deferred_adaln ? "on-demand" : std::to_string(kAdaLNTileRows).c_str(), s.ffn_rows, mib(s.live_peak),
                s.peak_layer.c_str(), mib(s.adaln_peak), mib(s.ffn_peak), mib(s.quant_scratch), mib(cuda_reserve));
        }
    }
}
}
