// SPDX-License-Identifier: Apache-2.0
#include "lora.h"
#include "filesystem_utils.h"
#include "h3_config.h"
#include "safetensors.h"
#include "shape_memory.h"

#include <layer.h>
#include <modelbin.h>
#include <paramdict.h>

#include <algorithm>
#include <climits>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <limits>
#include <map>
#include <set>
#include <string_view>

namespace h3
{
namespace
{
constexpr int kMergeRows = 256;
constexpr uint32_t kBf16Tag = 0x01348b83;
constexpr uint32_t kF16Tag = 0x01306b47;

float round_bf16(float value)
{
    uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    if ((bits & 0x7f800000u) != 0x7f800000u)
        bits += 0x7fffu + ((bits >> 16) & 1u);
    return ncnn::bfloat16_to_float32(static_cast<uint16_t>(bits >> 16));
}

bool remove_prefix(std::string_view& key, std::string_view prefix)
{
    if (key.substr(0, prefix.size()) != prefix)
        return false;
    key.remove_prefix(prefix.size());
    return true;
}

int block_index(std::string_view& key, int blocks)
{
    const size_t dot = key.find('.');
    if (dot == std::string_view::npos)
        return -1;
    int block;
    const auto result = std::from_chars(key.data(), key.data() + dot, block);
    if (result.ec != std::errc() || result.ptr != key.data() + dot || block < 0 || block >= blocks)
        return -1;
    key.remove_prefix(dot + 1);
    return block;
}

std::string gemm_name(int segment, int slot = 0)
{
    return "s" + std::to_string(segment) + "_gemm_" + std::to_string(slot);
}

std::string modulation_weight(int block)
{
    return block == kDiTBlocks ? "norm_out.linear.weight"
                               : "transformer_blocks." + std::to_string(block) + ".adaln_proj.linear.weight";
}

std::string modulation_bias(int block)
{
    return block == kDiTBlocks ? "norm_out.linear.bias"
                               : "transformer_blocks." + std::to_string(block) + ".adaln_proj.folded_bias";
}

int modulation_width(int block)
{
    return kDiTWidth * (block == kDiTBlocks ? 2 : 18);
}

struct Target
{
    bool modulation = false;
    int segment = -1;
    int slot = 0;
    int projections = 1;
    bool swap_gate = false;
};

Target target_for(std::string_view key)
{
    remove_prefix(key, "diffusion_model.");
    if (key == "audio_patch_proj")
        return { false, 1 };
    if (key == "final_layer.audio_out")
        return { false, 58 };
    if (key == "final_layer.adaln_proj.linear")
        return { true, 51 };

    int block = -1;
    int segment = -1;
    const bool diffusers = remove_prefix(key, "transformer_blocks.");
    if (diffusers || remove_prefix(key, "blocks."))
    {
        block = block_index(key, kDiTBlocks);
        if (block == -1)
            return {};
        segment = block + 6;
    }
    else if (remove_prefix(key, "token_refiner.blocks."))
    {
        const int refiner = block_index(key, 2);
        if (refiner == -1)
            return {};
        segment = refiner + 3;
    }
    else
        return {};

    // ComfyUI stores one contiguous Q/K/V matrix, and puts the SwiGLU gate
    // first. The ncnn graph uses separate Q/K/V projections and value first.
    if (key == "attn.qkv_proj")
        return { false, segment, 0, 3 };
    if (key == "attn.to_q")
        return { false, segment, 0 };
    if (key == "attn.to_k")
        return { false, segment, 1 };
    if (key == "attn.to_v")
        return { false, segment, 2 };
    if (key == "attn.out_proj" || key == "attn.to_out.0")
        return { false, segment, 3 };
    if (key == "mlp.fc1" || key == "ff.net.0.proj")
        return { false, segment, 4, 1, !diffusers };
    if (key == "mlp.fc2" || key == "ff.net.2")
        return { false, segment, 5 };
    if (block != -1 && key == "adaln_proj.linear")
        return { true, block + 1 };
    return {};
}

struct Patch
{
    WeightSpan span;
    const SafeTensor* down;
    const SafeTensor* up = nullptr;
    int rows = 0;
    int cols = 0;
    int source_row = 0;
    bool swap_gate = false;
    float scale = 1.f;
    const SafeTensors* file = nullptr;
    bool cast_bf16 = false;
};

using Patches = std::map<uint64_t, std::vector<Patch>>;

bool read_adapter(const Patch& patch, const SafeTensor& tensor, size_t offset, size_t count, float* values)
{
    if (!patch.file->read(tensor, offset, count, values))
        return false;
    if (patch.cast_bf16)
        for (size_t i = 0; i < count; i++)
            values[i] = round_bf16(values[i]);
    return true;
}

bool read_up(const Patch& patch, int row, int count, float* values)
{
    const int rank = patch.down->shape[0];
    const int source = patch.source_row + (patch.swap_gate ? (row + patch.rows / 2) % patch.rows : row);
    return read_adapter(patch, *patch.up, size_t(source) * rank, size_t(count) * rank, values);
}

bool merge_weight(const std::vector<Patch>& patches, void* data)
{
    const auto& shape = patches.front();
    const Patch* replacement = nullptr;
    std::vector<const Patch*> updates;
    int rank = 0;
    bool swap_gate = false;
    for (const auto& patch : patches)
    {
        if (patch.up)
        {
            updates.push_back(&patch);
            rank += patch.down->shape[0];
            swap_gate |= patch.swap_gate;
        }
        else
            replacement = &patch;
    }

    std::vector<float> base_values;
    if (replacement)
    {
        base_values.resize(shape.span.elements);
        if (!read_adapter(*replacement, *replacement->down, 0, base_values.size(), base_values.data()))
            return false;
    }

    const bool bf16 = shape.span.tag == kBf16Tag;
    const bool half = shape.span.tag == kF16Tag;
    const float scale = updates.size() == 1 ? updates.front()->scale : 1.f;
    const auto update = [&](size_t offset, size_t count, const float* delta)
    {
        auto* wide = static_cast<float*>(data);
        auto* narrow = static_cast<uint16_t*>(data);
        for (size_t i = 0; i < count; i++)
        {
            const size_t index = offset + i;
            const float base = replacement ? base_values[index]
                : bf16                     ? ncnn::bfloat16_to_float32(narrow[index])
                : half                     ? ncnn::float16_to_float32(narrow[index])
                                           : wide[index];
            float value = base;
            if (delta)
                value = scale == 1.f ? base + delta[i] : std::fma(scale, delta[i], base);
            if (!std::isfinite(value))
                return false;
            if (bf16)
                narrow[index] = ncnn::float32_to_bfloat16(value);
            else if (half)
                narrow[index] = ncnn::float32_to_float16(value);
            else
                wide[index] = value;
        }
        return true;
    };
    if (updates.empty())
        return update(0, shape.span.elements, nullptr);

    ncnn::Mat down(shape.cols, rank);
    if (down.empty())
        return false;
    int down_row = 0;
    for (const auto* patch : updates)
    {
        const int count = patch->down->shape[0];
        if (!read_adapter(*patch, *patch->down, 0, size_t(count) * shape.cols, down.row(down_row)))
            return false;
        down_row += count;
    }

    std::unique_ptr<ncnn::Layer> gemm(ncnn::create_layer_cpu("Gemm"));
    ncnn::ParamDict pd;
    pd.set(5, 1); // Constant B is the down projection.
    pd.set(8, shape.cols);
    pd.set(9, rank);
    if (!gemm || gemm->load_param(pd) || gemm->load_model(ncnn::ModelBinFromMatArray(&down)))
        return false;

    ncnn::Option opt;
    opt.num_threads = std::min(opt.num_threads, 8);
    opt.use_packing_layout = false;
    opt.use_fp16_packed = false;
    opt.use_fp16_storage = false;
    opt.use_fp16_arithmetic = false;
    opt.use_bf16_packed = false;
    opt.use_bf16_storage = false;
    if (gemm->create_pipeline(opt))
        return false;

    // Concatenate the ranks so all updates go through one FP32 GEMM and a single conversion to the stored type.
    std::vector<float> part(updates.size() > 1 ? size_t(rank) * kMergeRows : 0);
    bool valid = true;
    for (int row = 0; row < shape.rows;)
    {
        const int half_rows = shape.rows / 2;
        const int count = std::min(kMergeRows, (swap_gate && row < half_rows ? half_rows : shape.rows) - row);
        ncnn::Mat up(rank, count);
        if (up.empty())
        {
            valid = false;
            break;
        }
        if (updates.size() == 1)
            valid = read_up(*updates.front(), row, count, up);
        else
        {
            int col = 0;
            for (const auto* patch : updates)
            {
                const int width = patch->down->shape[0];
                if (!read_up(*patch, row, count, part.data()))
                {
                    valid = false;
                    break;
                }
                for (int y = 0; y < count; y++)
                    for (int x = 0; x < width; x++)
                        up.row(y)[col + x] = part[size_t(y) * width + x] * patch->scale;
                col += width;
            }
        }
        std::vector<ncnn::Mat> result(1);
        if (!valid || gemm->forward({ up }, result, opt) || result[0].w != shape.cols || result[0].h != count
            || !update(size_t(row) * shape.cols, size_t(count) * shape.cols, result[0]))
        {
            valid = false;
            break;
        }
        row += count;
    }
    gemm->destroy_pipeline(opt);
    return valid;
}

struct Adapter
{
    Adapter(std::string& error, const std::string& path, float strength)
        : file(error, path)
        , name(std::filesystem::path(path).filename().string())
        , parent(std::filesystem::path(path).parent_path().filename().string())
        , strength(strength)
    {
        if (!error.empty())
            return;
        pi = file.tensors.count("norm_out.linear.weight") != 0;
        for (const auto& entry : file.tensors)
            if (entry.first.find("dwd_") == 0)
            {
                error = "pi-H3 DWD requires a pixel refiner model";
                return;
            }
        pika = name.find("pika_h3_flex_turbo_") == 0;
        turbo = file.tensors.count("blocks.0.adaln_proj.linear.lora_A.weight") != 0
            || file.tensors.count("diffusion_model.blocks.0.adaln_proj.linear.lora_A.weight") != 0;
        if (pi)
        {
            const auto label = parent + "/" + name;
            pi_nfe = label.find("2step") != std::string::npos ? 2 : label.find("4step") != std::string::npos ? 4 : -1;
        }
    }

    SafeTensors file;
    std::string name, parent;
    float strength;
    bool pi = false;
    bool pika = false;
    bool turbo = false;
    int pi_nfe = 0;
};
}

struct Lora::Impl
{
    Impl(std::string& error, const std::vector<LoraInput>& inputs)
    {
        adapters.reserve(inputs.size());
        for (const auto& input : inputs)
        {
            const auto& adapter = adapters.emplace_back(error, input.path, input.strength);
            if (!error.empty())
                return;
            if (adapter.pi)
            {
                if (pi)
                {
                    error = "multiple pi-H3 adapters replace the same model weights";
                    return;
                }
                pi = &adapter;
                preset = &adapter;
            }
            else if (!preset && (adapter.pika || adapter.turbo))
                preset = &adapter;
        }
    }

    std::vector<Adapter> adapters;
    const Adapter* pi = nullptr;
    const Adapter* preset = nullptr;
    std::unique_ptr<SafeTensors> pi_base;
    std::string bank_key;
    std::map<Component, Patches> patches;
    std::map<Component, std::map<std::string, std::vector<Patch>>> residuals;
    std::map<Component, uint64_t> workspace;
};

Lora::Lora(std::string& error, const std::vector<LoraInput>& inputs)
    : impl_(std::make_unique<Impl>(error, inputs))
{
}

Lora::~Lora() = default;

int Lora::default_steps() const
{
    const auto* adapter = impl_->preset;
    if (!adapter)
        return 0;
    if (adapter->pi)
        return adapter->pi_nfe > 0 ? adapter->pi_nfe + 1 : 0;
    if (adapter->pika)
        return adapter->name.find("_2step_") != std::string::npos ? 3
            : adapter->name.find("_8step_") != std::string::npos  ? 9
                                                                 : 5;
    return adapter->name.find("v4") != std::string::npos ? 7 : 5;
}

bool Lora::simple_schedule() const
{
    return impl_->preset && impl_->preset->pika;
}
int Lora::pi_steps() const
{
    return impl_->pi ? impl_->pi->pi_nfe : 0;
}
float Lora::video_shift(float base, bool reference) const
{
    return simple_schedule() && !reference ? 6.f : base;
}

const std::string& Lora::modulation_key() const
{
    return impl_->bank_key;
}

uint64_t Lora::loading_workspace(Component component) const
{
    const auto it = impl_->workspace.find(component);
    return it == impl_->workspace.end() ? 0 : it->second;
}

int Lora::residual_rank(Component component, const std::string& name) const
{
    const auto stage = impl_->residuals.find(component);
    if (stage == impl_->residuals.end()) return 0;
    const auto target = stage->second.find(name);
    if (target == stage->second.end()) return 0;
    int rank = 0;
    for (const auto& patch : target->second) rank += patch.down->shape[0];
    return rank;
}

bool Lora::residual_factors(Component component, const std::string& name, ncnn::Mat& down, ncnn::Mat& up) const
{
    const int rank = residual_rank(component, name);
    if (!rank) return false;
    const auto& updates = impl_->residuals.at(component).at(name);
    const int k = updates.front().cols, n = updates.front().rows;
    down.create(k, rank, size_t(2));
    up.create(rank, n, size_t(2));
    if (down.empty() || up.empty()) return false;
    const auto store = [](float value, uint16_t& dst) {
        if (!std::isfinite(value)) return false;
        dst = ncnn::float32_to_bfloat16(round_bf16(value));
        return (dst & 0x7f80u) != 0x7f80u;
    };
    int offset = 0;
    for (const auto& patch : updates)
    {
        const int r = patch.down->shape[0];
        std::vector<float> block(size_t(kMergeRows) * std::max(k, r));
        for (int row = 0; row < r;)
        {
            const int count = std::min(kMergeRows, r - row);
            if (!read_adapter(patch, *patch.down, size_t(row) * k, size_t(count) * k, block.data())) return false;
            auto* dest = down.row<uint16_t>(offset + row);
            for (size_t i = 0; i < size_t(count) * k; ++i)
                if (!store(block[i], dest[i])) return false;
            row += count;
        }
        // ComfyUI fuses Q/K/V and swaps the two SwiGLU projections. Keep
        // individual reads within a half so read_up can permute them safely.
        for (int row = 0; row < n;)
        {
            const int end = patch.swap_gate && row < n / 2 ? n / 2 : n;
            const int count = std::min(kMergeRows, end - row);
            if (!read_up(patch, row, count, block.data())) return false;
            for (int y = 0; y < count; ++y)
            {
                auto* dest = up.row<uint16_t>(row + y) + offset;
                for (int j = 0; j < r; ++j)
                    if (!store(block[size_t(y) * r + j] * patch.scale, dest[j])) return false;
            }
            row += count;
        }
        offset += r;
    }
    return true;
}

bool Lora::configure(std::string& error, const std::string& model, bool reference)
{
    const auto fail = [&](std::string message) {
        error = std::move(message);
        return false;
    };
    auto& lora = *impl_;
    if (lora.pi && (reference || lora.pi->strength != 1.f))
        return fail("pi-H3 adapters require the FL2VA fixed build and strength 1");

    const Component core = reference ? Component::ReferenceTransformerCore : Component::TransformerCore;
    const Component producer = reference ? Component::ReferenceModulations : Component::Modulations;
    std::map<Component, WeightSpans> layouts;
    std::map<Component, std::shared_ptr<const MemoryGraph>> graphs;
    const auto node = [&](Component component, const std::string& layer) -> const MemoryNode*
    {
        auto graph = graphs.find(component);
        if (graph == graphs.end())
        {
            const auto path = model + "/" + model_path(component);
            const auto param = read_memory_graph(error, path + ".ncnn.param");
            if (!param)
                return nullptr;
            MemoryGraph inventory = *param;
            inspect_weight_storage(error, path + ".ncnn.bin", inventory, &layouts[component]);
            if (!error.empty())
                return nullptr;
            graph = graphs.emplace(component, param).first;
        }
        const auto& nodes = graph->second->nodes;
        const auto it = std::find_if(nodes.begin(), nodes.end(), [&](const auto& value) { return value.name == layer; });
        if (it != nodes.end())
            return &*it;
        error = "LoRA target layer missing from ncnn graph: " + layer;
        return nullptr;
    };
    for (const auto& adapter : lora.adapters)
    {
        const auto insert = [&](Component component, const std::string& layer, size_t index, Patch patch)
        {
            const auto& layout = layouts.find(component)->second;
            const auto target = layout.find(layer);
            if (target == layout.end() || index >= target->second.size())
                return fail("missing LoRA weight target: " + layer);
            const auto& spans = target->second;
            patch.span = spans[index];
            const uint64_t elements = uint64_t(patch.rows) * patch.cols;
            if (patch.span.elements != elements)
                return fail("incompatible LoRA weight target: " + layer);
            if (adapter.strength == 0.f)
                return true;
            patch.file = &adapter.file;
            patch.cast_bf16 = adapter.pi;
            if (patch.span.packed_int4)
            {
                const auto* target_node = node(component, layer);
                if (!patch.up || component != core || index || !target_node || target_node->inputs.size() != 1
                    || target_node->integer(error, 2) || target_node->integer(error, 11)
                    || target_node->integer(error, 13) || target_node->integer(error, 14)
                    || (target_node->integer(error, 31) & 4))
                    return fail("unsupported packed LoRA projection at " + layer);
                float gemm_alpha = 1.f;
                const auto alpha = target_node->parameters.find(0);
                if (alpha != target_node->parameters.end() && !parse_float(alpha->second, gemm_alpha))
                    return fail("invalid packed Gemm alpha at " + layer);
                patch.scale *= gemm_alpha;
                if (!std::isfinite(patch.scale)) return fail("invalid packed LoRA scale at " + layer);
                auto& updates = lora.residuals[component][layer];
                for (const auto& other : updates)
                    if (other.file == patch.file) return fail("duplicate LoRA weight target: " + layer);
                const uint64_t rank = uint64_t(residual_rank(component, layer)) + patch.down->shape[0];
                if (rank * std::max(patch.rows, patch.cols) > INT_MAX)
                    return fail("combined residual rank is too large at " + layer);
                updates.push_back(patch);
                auto& peak = lora.workspace[component];
                peak = std::max<uint64_t>(peak, 2 * rank * (uint64_t(patch.cols) + patch.rows)
                    + 4ull * kMergeRows * std::max(patch.cols, patch.down->shape[0]));
                return true;
            }
            if (patch.span.tag != 0 && patch.span.tag != 0x0002C056u
                && patch.span.tag != kBf16Tag && patch.span.tag != kF16Tag)
                return fail("unsupported LoRA weight format at " + layer);
            // Merge all adapters against the original file offsets, including Pika.
            auto& group = lora.patches[component][patch.span.offset];
            for (const auto& previous : group)
                if (previous.file == patch.file || (!previous.up && !patch.up))
                    return fail("duplicate LoRA weight target: " + layer);
            group.push_back(patch);
            return true;
        };

        std::set<std::string> consumed;
        if (adapter.pi)
        {
            lora.pi_base = std::make_unique<SafeTensors>(error, model + "/transformer/pi-h3.safetensors");
            if (!error.empty() || !lora.pi_base->tensor(error, "time_embedder.table", { 1025, 8 }))
                return false;
            for (int block = 0; block <= kDiTBlocks; block++)
            {
                const auto& bias = block == kDiTBlocks ? adapter.file : *lora.pi_base;
                const int width = modulation_width(block);
                if (!adapter.file.tensor(error, modulation_weight(block), { width, 8 })
                    || !bias.tensor(error, modulation_bias(block), { width }))
                    return false;
                consumed.insert(modulation_weight(block));
            }
            consumed.insert(modulation_bias(kDiTBlocks));
            const auto replace = [&](const std::string& name, int count, int width, const std::string& layer, int index)
            {
                if (!node(core, layer))
                    return false;
                const auto shape = width == 1 ? std::vector<int> { count } : std::vector<int> { count, width };
                const auto* tensor = adapter.file.tensor(error, name, shape);
                if (!tensor || !insert(core, layer, index, { {}, tensor, nullptr, count, width }))
                    return false;
                consumed.insert(name);
                return true;
            };
            if (!replace("norm_out.norm.weight", kDiTWidth, 1, "s56_rmsn_0", 0))
                return false;
            for (const auto& head : { std::string("proj_out"), std::string("audio_proj_out") })
            {
                const bool audio = head == "audio_proj_out";
                const int rows = audio ? 32 : 96;
                const auto layer = gemm_name(audio ? 58 : 57);
                if (!replace(head + ".weight", rows, kDiTWidth, layer, 0)
                    || !replace(head + ".bias", rows, 1, layer, 1))
                    return false;
            }
        }

        size_t pairs = 0;
        bool modifies_modulations = false;
        for (const auto& entry : adapter.file.tensors)
        {
            const std::string_view name(entry.first);
            constexpr std::string_view a_suffix = ".lora_A.weight";
            constexpr std::string_view down_suffix = ".lora_down.weight";
            const bool a_format = name.size() >= a_suffix.size() && name.substr(name.size() - a_suffix.size()) == a_suffix;
            const auto suffix = a_format ? a_suffix : down_suffix;
            if (name.size() <= suffix.size() || name.substr(name.size() - suffix.size()) != suffix)
                continue;
            const std::string prefix(name.substr(0, name.size() - suffix.size()));
            const std::string up_key = prefix + (a_format ? ".lora_B.weight" : ".lora_up.weight");
            const auto target = target_for(prefix);
            if (target.segment < 0)
                return fail("unsupported H3 LoRA target: " + prefix);
            const Component component = target.modulation ? producer : core;
            const auto layer = gemm_name(target.segment, target.slot);
            const auto* base = node(component, layer);
            if (!base)
                return false;
            const int cols = base->integer(error, 9);
            const int rows = base->integer(error, 8);
            const auto& down = entry.second;
            if (base->type != "Gemm" || base->integer(error, 4) != 0 || base->integer(error, 5) != 1
                || base->integer(error, 3) != 1 || !error.empty() || cols <= 0 || rows <= 0 || down.shape.size() != 2
                || down.shape[1] != cols || (target.swap_gate && rows % 2 != 0))
                return fail("incompatible H3 LoRA projection " + prefix + " at " + layer);
            const int rank = down.shape[0];
            if (rank > std::min(cols, rows * target.projections))
                return fail("invalid LoRA rank for " + prefix);
            const auto* up = adapter.file.tensor(error, up_key, { rows * target.projections, rank });
            if (!up)
                return false;
            float scale = adapter.strength;
            const auto alpha = adapter.file.tensors.find(prefix + ".alpha");
            if (alpha != adapter.file.tensors.end())
            {
                float value = 0.f;
                if (alpha->second.elements != 1 || !adapter.file.read(alpha->second, 0, 1, &value))
                    return fail("invalid LoRA alpha for " + prefix);
                scale *= value / rank;
                consumed.insert(alpha->first);
            }
            else if (const auto it = adapter.file.metadata.find("ss_network_alpha"); it != adapter.file.metadata.end())
            {
                if (!it->second.empty() && it->second != "None")
                {
                    float value = 0.f;
                    if (!parse_float(it->second, value, false))
                        return fail("invalid LoRA alpha for " + prefix);
                    scale *= value / rank;
                }
            }
            if (!std::isfinite(scale))
                return fail("invalid LoRA scale for " + prefix);
            if (target.modulation && scale != 0.f)
            {
                if (lora.pi)
                    return fail("pi-H3 replaces the modulation projections targeted by " + adapter.name);
                modifies_modulations = true;
            }
            for (int projection = 0; projection < target.projections; projection++)
            {
                const auto part = gemm_name(target.segment, target.slot + projection);
                const auto* projection_node = node(component, part);
                if (!projection_node)
                    return false;
                if (projection_node->integer(error, 8) != rows || projection_node->integer(error, 9) != cols)
                    return fail("incompatible Q/K/V projection in " + part);
                if (!insert(component, part, 0, { {}, &down, up, rows, cols, rows * projection, target.swap_gate, scale }))
                    return false;
            }
            consumed.insert(entry.first);
            consumed.insert(up_key);
            pairs++;
        }
        if (!pairs)
            return fail("no H3 LoRA tensors found");
        for (const auto& entry : adapter.file.tensors)
            if (!consumed.count(entry.first))
                return fail("unsupported or unpaired adapter tensor: " + entry.first);

        if (modifies_modulations)
        {
            char scale[32];
            std::snprintf(scale, sizeof(scale), "%a", adapter.strength);
            const auto key = adapter.file.content_key(error);
            if (!error.empty())
                return false;
            lora.bank_key += (lora.bank_key.empty() ? "lora-v1:" : ":") + key + ":" + scale;
        }
        std::fprintf(stderr, "LoRA %s, %zu projection pairs, strength %.4g\n", adapter.name.c_str(), pairs, adapter.strength);
    }

    if (lora.pi)
    {
        // pi-H3 requires strength 1. The other adapters leave its modulation tables intact.
        const auto adapter_key = lora.pi->file.content_key(error);
        if (!error.empty())
            return false;
        const auto base_key = lora.pi_base->content_key(error);
        if (!error.empty())
            return false;
        lora.bank_key = "pi-h3-v2:" + adapter_key + ":0x1p+0:" + base_key;
    }

    for (const auto& [component, groups] : lora.patches)
        for (const auto& [offset, group] : groups)
        {
            uint64_t rank = 0, replacement_bytes = 0;
            for (const auto& patch : group)
                if (patch.up)
                    rank += patch.down->shape[0];
                else
                    replacement_bytes = 4 * patch.span.elements;
            if (rank > std::numeric_limits<int>::max())
                return fail("combined LoRA rank is too large");
            // Include FP32 source, CPU Gemm packing and the current output batch.
            const uint64_t cols = group.front().cols;
            const uint64_t workspace = replacement_bytes + (rank == 0 ? 0
                : 4 * (3 * rank * cols + 3 * rank * kMergeRows + 3 * uint64_t(kMergeRows) * cols));
            auto& maximum = lora.workspace[component];
            maximum = std::max(maximum, workspace);
        }
    return true;
}

bool Lora::patch_weight(Component component, uint64_t offset, void* data, uint64_t bytes) const
{
    const auto merged = impl_->patches.find(component);
    if (merged == impl_->patches.end())
        return true;
    const auto patch = merged->second.find(offset);
    if (patch == merged->second.end())
        return true;
    if (!data || (bytes && patch->second.front().span.bytes != bytes))
        return false;
    return merge_weight(patch->second, data);
}

bool Lora::make_modulations(std::string& error, const std::vector<float>& times, std::vector<ncnn::Mat>& values) const
{
    const auto& base = *impl_->pi_base;
    const auto& file = impl_->pi->file;
    std::vector<float> table(1025 * 8);
    const auto* table_tensor = base.tensor(error, "time_embedder.table", { 1025, 8 });
    if (!table_tensor)
        return false;
    if (!base.read(*table_tensor, 0, table.size(), table.data()))
    {
        error = "cannot read pi-H3 timestep table";
        return false;
    }
    // LakonLab casts the pruned checkpoint and replacement weights to the
    // transformer's dtype before evaluating the timestep path.
    for (float& value : table)
        value = round_bf16(value);
    std::vector<float> embeddings(times.size() * 8);
    for (size_t row = 0; row < times.size(); row++)
    {
        const float coord = std::clamp(times[row], 0.f, 1.f) * 1024;
        const int lo = int(coord), hi = std::min(lo + 1, 1024);
        for (int j = 0; j < 8; j++)
        {
            const float first = table[lo * 8 + j], last = table[hi * 8 + j];
            const float v = std::fma(coord - lo, last - first, first);
            embeddings[row * 8 + j] = round_bf16(v);
        }
    }
    for (int block = 0; block <= kDiTBlocks; block++)
    {
        const auto& bias_file = block == kDiTBlocks ? file : base;
        const int width = modulation_width(block);
        std::vector<float> weight(size_t(width) * 8), bias(width);
        const auto* weight_tensor = file.tensor(error, modulation_weight(block), { width, 8 });
        if (!weight_tensor)
            return false;
        const auto* bias_tensor = bias_file.tensor(error, modulation_bias(block), { width });
        if (!bias_tensor)
            return false;
        if (!file.read(*weight_tensor, 0, weight.size(), weight.data())
            || !bias_file.read(*bias_tensor, 0, bias.size(), bias.data()))
        {
            error = "cannot read pi-H3 modulation projection";
            return false;
        }
        ncnn::Mat output(width, int(times.size()));
        if (output.empty())
        {
            error = "cannot allocate pi-H3 modulation table";
            return false;
        }
        for (float& value : weight)
            value = round_bf16(value);
        for (float& value : bias)
            value = round_bf16(value);
        for (size_t row = 0; row < times.size(); row++)
        {
            float* dst = output.row(int(row));
            for (int i = 0; i < width; i++)
            {
                float sum = bias[i];
                for (int j = 0; j < 8; j++)
                {
                    const float w = weight[i * 8 + j];
                    sum = std::fma(w, embeddings[row * 8 + j], sum);
                }
                dst[i] = round_bf16(sum);
            }
        }
        values.push_back(std::move(output));
    }
    return true;
}
}
