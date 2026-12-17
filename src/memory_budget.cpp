// SPDX-License-Identifier: Apache-2.0
#include "memory_budget.h"
#include "runtime.h"
#include "scheduler.h"
#include "lora.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace h3
{
// Reserve workspace for concurrently live activations, CUDA handles and operator scratch.
// These estimates are for admission and streaming, not exact allocator peaks.
MemoryPlan plan_memory(std::string& error, const std::string& model, int device,
    const std::vector<MemoryWorkload>& workloads, uint64_t ram_budget, uint64_t vram_budget, bool estimate)
{
    MemoryPlan plan;
    const auto mem = query_memory(error, device);
    if (!error.empty()) return {};
    const uint64_t free_ram = mem.ram_available + mem.process_resident;
    plan.ram_budget = ram_budget ? (estimate ? ram_budget : std::min(ram_budget, free_ram)) : free_ram;
    plan.vram_budget = vram_budget ? (estimate ? vram_budget : std::min(vram_budget, mem.vram_available)) : mem.vram_available;

    const char* mode = std::getenv("NCNN_CUDA_GEMM_W4A8");
    const bool w4a8 = mode && std::strcmp(mode, "1") == 0;
    std::array<uint64_t, size_t(Component::Count)> projection_rows {};
    const auto use = [&](Component c, uint64_t temporary, uint64_t host = 0, uint64_t rows = 0) {
        auto& stage = plan.stages[size_t(c)];
        stage.used = true;
        stage.workspace = std::max(stage.workspace, 1280 * kMiB + temporary);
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
        uint64_t rows = text + video + 2 * w.audio_frames;
        for (const auto& r : w.references)
        {
            if (r.frames)
            {
                const uint64_t d = r.frames == 1 ? 1 : (r.frames + 16) / 17 * 5;
                rows += uint64_t(r.width) * r.height / 1024 * d;
                use(r.frames == 1 ? Component::VideoEncoder : Component::TemporalVideoEncoder, 1024 * kMiB);
            }
            if (r.samples)
            {
                rows += 2 * ((uint64_t(r.samples) + 799) / 800);
                use(Component::AudioEncoder, 512 * kMiB, 0, (uint64_t(r.samples) + 799) / 800);
            }
        }
        if (w.max_vision_patches)
            use(Component::Vision, uint64_t(w.max_vision_patches) * 160 * 1024, w.resized_vision_bytes, w.max_vision_patches);
        use(Component::Text, text * 256 * 1024 + text * text * 4, text * 5120 * 20 + text * text * 4, text);
        use(w.ref2va ? Component::ReferenceTransformerCore : Component::TransformerCore, rows * 224 * 1024, 0, rows);
        use(Component::AudioDecoder, uint64_t(w.audio_frames) * 2 * kMiB, 0, w.audio_frames);
        use(Component::VideoDecoder, 1024 * kMiB, pixels * 28 * 3 * 4 * 4);
        retained += text * 5120 * 4 + rows * 96 * 4;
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
        inspect_weight_storage(error, path + ".ncnn.bin", *graph, &spans);
        if (!error.empty()) return {};
        struct Candidate { std::string name; uint64_t bytes; };
        std::vector<Candidate> candidates;
        uint64_t staging = 0, activation_scratch = 0;
        for (const auto& node : graph->nodes)
        {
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
                bytes = n * ((k + 1) / 2);
                // Bias, block divisors and optional input multipliers are FP32 on CUDA.
                for (size_t j = 1; j < weights.size(); ++j)
                    bytes += weights[j].elements * 4;
                // Resident ModelBin can temporarily hold both the packed file
                // buffer and its Mat. No dense FP32 version of B is materialized.
                staging = std::max(staging, 2 * bytes);
                if (w4a8)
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
                candidates.push_back({node.name, bytes});
        }
        if (!error.empty()) return {};
        stage.workspace += activation_scratch;
        stage.host += base + retained + staging + (lora ? lora->loading_workspace(component) : 0);
        // Keep as many weights as possible resident while reserving one streamed projection.
        std::stable_sort(candidates.begin(), candidates.end(), [](const Candidate& a, const Candidate& b) {
            return a.bytes > b.bytes;
        });
        for (const auto& c : candidates)
        {
            if (stage.resident + stage.workspace + stage.largest_layer <= plan.vram_budget) break;
            stage.largest_layer = std::max(stage.largest_layer, c.bytes);
            stage.resident -= c.bytes;
            stage.stream_bytes += c.bytes;
            stage.streamed.emplace(c.name, spans.at(c.name));
            stage.native_bf16.erase(c.name);
        }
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
    }
}
}
