// SPDX-License-Identifier: Apache-2.0
#include "lora.h"
#include "artifact_hash.h"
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
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <set>
#include <sstream>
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
    // An online residual runs after Gemm's output scaling. When baking into
    // B itself the original layer still applies alpha, so don't bake it twice.
    float gemm_alpha = 1.f;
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

// Match the ncnndit2int minmax, block=64, act=float recipe used by
// tools/quantize_h3.cpp. Accumulate the LoRA delta before the only rounding.
bool quantize_401(
    unsigned char* row, int cols, float* divisors, const uint16_t* base, const float* delta, float strength)
{
    for (int start = 0; start < cols; start += 64)
    {
        const int count = std::min(cols - start, 64);
        float values[64];
        float peak = 0.f;
        for (int i = 0; i < count; ++i)
        {
            const int k = start + i;
            float value = ncnn::bfloat16_to_float32(base[k]);
            if (delta)
                value += strength * delta[k];
            if (!std::isfinite(value))
                return false;
            values[i] = value;
            peak = std::max(peak, std::abs(value));
        }
        const float scale = peak == 0.f ? 1.f : 7.f / peak;
        if (!std::isfinite(scale) || !(scale > 0.f))
            return false;
        divisors[start / 64] = scale;
        const auto nibble = [&](float value) { return std::clamp(int(std::round(value * scale)), -7, 7) & 15; };
        for (int i = 0; i < count; i += 2)
            row[(start + i) / 2] = nibble(values[i]) | ((i + 1 < count ? nibble(values[i + 1]) : 0) << 4);
    }
    return true;
}

bool merge_weight(const std::vector<Patch>& patches, void* data, const WeightSpan* packed = nullptr,
    std::ifstream* bf16_source = nullptr)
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
    const auto ptr = [&](const WeightSpan& span)
    { return reinterpret_cast<float*>(static_cast<unsigned char*>(data) + (span.offset - shape.span.offset)); };
    std::vector<uint16_t> tile;
    const auto update = [&](size_t offset, size_t count, const float* delta)
    {
        if (packed)
        {
            const int rows = int(count / shape.cols);
            const int blocks = (shape.cols + 63) / 64;
            const size_t stride = (shape.cols + 1) / 2;
            if (!bf16_source || !delta)
                return false;
            {
                tile.resize(count);
                if (!bf16_source->read(reinterpret_cast<char*>(tile.data()), count * sizeof(uint16_t)))
                    return false;
                // Detect a different checkpoint with the same tensor shapes.
                // Recreate the first block of every tile before modifying it.
                unsigned char sample[32] {};
                float divisor;
                const size_t y = offset / shape.cols;
                const int width = std::min(64, shape.cols);
                if (!quantize_401(sample, width, &divisor, tile.data(), nullptr, 0.f)
                    || divisor != ptr(*packed)[y * blocks]
                    || std::memcmp(sample, static_cast<unsigned char*>(data) + y * stride, (width + 1) / 2) != 0)
                {
                    std::fprintf(stderr, "BF16 source does not reproduce INT4 401 at row %zu\n", y);
                    return false;
                }
            }
            int bad = 0;
#pragma omp parallel for num_threads(8) reduction(| : bad)
            for (int i = 0; i < rows; ++i)
            {
                const size_t y = offset / shape.cols + i;
                auto* bytes = static_cast<unsigned char*>(data) + y * stride;
                auto* scales = ptr(*packed) + y * blocks;
                const auto* update_row = delta + size_t(i) * shape.cols;
                if (!quantize_401(bytes, shape.cols, scales, tile.data() + size_t(i) * shape.cols, update_row, scale))
                    bad = 1;
            }
            return bad == 0;
        }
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
    std::string content_key;
};

namespace fs = std::filesystem;
constexpr char kFusedBin[] = "transformer-core.ncnn.bin";
constexpr char kFusedManifest[] = "manifest.txt";

// Match the bank cache's bounded startup cost. Fingerprint small graphs in
// full. Check size, modification time, and distributed samples of large bins.
std::string file_stamp(std::string& error, const fs::path& path)
{
    const uint64_t size = fsutil::file_size(error, path);
    if (!error.empty())
        return {};
    const auto modified = fsutil::last_write_time(error, path);
    if (!error.empty())
        return {};
    std::ifstream stream(path, std::ios::binary);
    std::vector<char> buffer(std::min<uint64_t>(size, 256 * 1024));
    uint64_t hash = kHashStart;
    const auto last = size - buffer.size();
    for (int i = 0; i <= 32; ++i)
    {
        stream.seekg(std::streamoff(last * i / 32));
        if (!size || !stream.read(buffer.data(), buffer.size()))
        {
            error = "cannot fingerprint LoRA weights: " + path.string();
            return {};
        }
        hash = hash_bytes(hash, buffer.data(), buffer.size());
        if (!last)
            break;
    }
    return std::to_string(size) + " " + std::to_string(modified.time_since_epoch().count()) + " "
        + std::to_string(hash);
}

struct ExportStage
{
    fs::path path;
    ~ExportStage()
    {
        if (path.empty())
            return;
        std::error_code ec;
        fs::remove(path / kFusedBin, ec);
        fs::remove(path / kFusedManifest, ec);
        fs::remove(path, ec);
    }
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
    std::map<uint64_t, WeightSpan> packed;
    Component core = Component::Count;
    std::string core_path, fused_path;

    std::string export_key(std::string& error) const
    {
        if (core == Component::Count || !fused_path.empty() || (!patches.count(core) && !residuals.count(core)))
        {
            error = "LoRA fusion requires a configured adapter with unmerged DiT core projections";
            return {};
        }
        std::ostringstream key;
        key << "H3-CORE-2\n"
            << model_path(core) << "\nparam " << file_stamp(error, core_path + ".param") << "\nbase "
            << file_stamp(error, core_path + ".bin") << "\nbank " << bank_key << '\n';
        for (const auto& adapter : adapters)
        {
            if (!error.empty())
                return {};
            auto digest = adapter.content_key;
            if (digest.empty())
                digest = adapter.file.content_key(error);
            key << "lora " << digest << ' ' << std::hexfloat << adapter.strength << '\n';
        }
        return key.str();
    }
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
                    if (!store(block[size_t(y) * r + j] * (patch.scale * patch.gemm_alpha), dest[j]))
                        return false;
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
    for (auto& adapter : lora.adapters)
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
                patch.gemm_alpha = gemm_alpha;
                if (!std::isfinite(patch.scale * gemm_alpha))
                    return fail("invalid packed LoRA scale at " + layer);
                const int mode = int(target_node->integer(error, 18));
                if (mode == 401)
                    lora.packed[patch.span.offset] = spans.back();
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
            adapter.content_key = adapter.file.content_key(error);
            if (!error.empty())
                return false;
            lora.bank_key += (lora.bank_key.empty() ? "lora-v1:" : ":") + adapter.content_key + ":" + scale;
        }
        if (adapter.pi)
            adapter.content_key = adapter.file.content_key(error);
        if (!error.empty())
            return false;
        std::fprintf(stderr, "LoRA %s, %zu projection pairs, strength %.4g\n", adapter.name.c_str(), pairs, adapter.strength);
    }

    if (lora.pi)
    {
        // pi-H3 requires strength 1. The other adapters leave its modulation tables intact.
        const auto& adapter_key = lora.pi->content_key;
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
    lora.core = core;
    lora.core_path = model + "/" + model_path(core) + ".ncnn";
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

bool Lora::export_core(std::string& error, const std::string& directory, const std::string& base_directory) const
{
    const auto fail = [&](std::string message)
    {
        error = std::move(message);
        return false;
    };
    const auto& lora = *impl_;
    const auto fingerprint = lora.export_key(error);
    if (!error.empty())
        return false;
    // INT4 -> INT4 requantization can erase low-amplitude LoRA updates.
    // A packed export always starts from the matching, unquantized H3 model.
    std::ifstream bf16;
    std::map<uint64_t, uint64_t> bf16_offsets;
    std::string origin = "native";
    if (const auto updates = lora.residuals.find(lora.core); updates != lora.residuals.end())
    {
        const auto default_dir
            = fs::path(lora.core_path).parent_path().parent_path().parent_path().parent_path() / "h3";
        const auto base_dir = base_directory.empty() ? default_dir : fs::path(base_directory);
        const auto base = (base_dir / model_path(lora.core)).string() + ".ncnn";
        if (!fsutil::is_regular_file(error, base + ".param") || !fsutil::is_regular_file(error, base + ".bin"))
            return fail(
                "INT4 fusion requires original BF16 weights. Set --lora-base DIR (looked for " + base + ".bin)");
        const auto source_graph = read_memory_graph(error, base + ".param");
        if (!source_graph)
            return false;
        const auto target_graph = read_memory_graph(error, lora.core_path + ".param");
        if (!target_graph)
            return false;
        if (source_graph->nodes.size() != target_graph->nodes.size())
            return fail("BF16 model and target graph have different layer counts");
        WeightSpans sources;
        inspect_weight_storage(error, base + ".bin", *source_graph, &sources);
        if (!error.empty())
            return false;
        for (size_t i = 0; i < target_graph->nodes.size(); ++i)
        {
            const auto& node = target_graph->nodes[i];
            const auto& original = source_graph->nodes[i];
            auto parameters = node.parameters;
            if (node.type == "Gemm" && node.integer(error, 18) == 401)
                parameters.erase(18);
            if (node.type != original.type || node.name != original.name || parameters != original.parameters
                || node.inputs != original.inputs || node.outputs != original.outputs)
                return fail("incompatible BF16 base graph or unsupported INT4 recipe at " + node.name);
        }
        for (const auto& [layer, patches] : updates->second)
        {
            const auto& span = patches.front().span;
            const auto it = sources.find(layer);
            if (!lora.packed.count(span.offset) || it == sources.end() || it->second.empty()
                || it->second.front().tag != kBf16Tag || it->second.front().elements != span.elements)
                return fail("expected BF16 source and minmax INT4 401 target at " + layer);
            bf16_offsets.emplace(span.offset, it->second.front().offset);
        }
        const auto identity = file_stamp(error, base + ".param") + " " + file_stamp(error, base + ".bin");
        if (!error.empty())
            return false;
        origin = "bf16-minmax-401 " + std::to_string(hash_bytes(kHashStart, identity.data(), identity.size()));
        bf16.open(base + ".bin", std::ios::binary);
        if (!bf16)
            return fail("cannot open BF16 base " + base);
        std::fprintf(stderr, "Merging LoRA into BF16 before INT4 401 quantization: %s.bin\n", base.c_str());
    }
    else if (!base_directory.empty())
        return fail("--lora-base applies only to INT4 401 fusion");
    const std::string source = lora.core_path + ".bin";
    const uint64_t total = fsutil::file_size(error, source);
    if (!error.empty())
        return false;
    auto target = fs::path(directory).lexically_normal();
    if (target.filename().empty())
        target = target.parent_path();
    if (target.empty() || fsutil::exists(error, target))
        return fail("use a new directory for the fused DiT core: " + directory);
    if (!error.empty())
        return false;
    if (target.has_parent_path())
        fsutil::create_directories(error, target.parent_path());
    if (!error.empty())
        return false;
    const auto suffix = std::chrono::steady_clock::now().time_since_epoch().count();
    const auto temporary = fs::path(target.string() + ".part-" + std::to_string(suffix));
    std::error_code ec;
    if (!fs::create_directory(temporary, ec))
        return fail("cannot stage LoRA export: " + temporary.string() + " " + ec.message());
    ExportStage stage { temporary };
    const auto free = fs::space(temporary, ec);
    if (!ec && free.available < total)
        return fail("insufficient disk space for the " + std::to_string(total) + "-byte fused DiT core");

    // Process in file order. Copy unmodified ranges, including ncnn storage
    // tags, through a small buffer. Hold at most one projection at a time.
    std::map<uint64_t, const std::vector<Patch>*> groups;
    if (const auto it = lora.patches.find(lora.core); it != lora.patches.end())
        for (const auto& [offset, patches] : it->second)
            groups.emplace(offset, &patches);
    if (const auto it = lora.residuals.find(lora.core); it != lora.residuals.end())
        for (const auto& [layer, patches] : it->second)
            if (!groups.emplace(patches.front().span.offset, &patches).second)
                return fail("duplicate LoRA export projection at " + layer);
    std::ifstream input(source, std::ios::binary);
    std::ofstream output(temporary / kFusedBin, std::ios::binary);
    if (!input || !output)
        return fail("cannot open source or destination for DiT fusion");
    std::vector<char> buffer(1024 * 1024);
    uint64_t position = 0;
    const auto copy_until = [&](uint64_t end)
    {
        if (end < position || end > total)
            return false;
        while (position < end)
        {
            const auto n = std::min<uint64_t>(end - position, buffer.size());
            if (!input.read(buffer.data(), n) || !output.write(buffer.data(), n))
                return false;
            position += n;
        }
        return true;
    };
    size_t done = 0;
    for (const auto& [offset, group] : groups)
    {
        const auto& span = group->front().span;
        const auto* layout = span.packed_int4 ? &lora.packed.at(offset) : nullptr;
        if (layout && !bf16.seekg(static_cast<std::streamoff>(bf16_offsets.at(offset))))
            return fail("cannot locate BF16 source projection for target at " + std::to_string(offset));
        const auto& last = layout ? *layout : span;
        const auto bytes = last.offset + last.bytes - offset;
        if (!copy_until(offset) || bytes > total - offset)
            return fail("cannot copy DiT weights before offset " + std::to_string(offset));
        buffer.resize(bytes);
        if (!input.read(buffer.data(), bytes) || !merge_weight(*group, buffer.data(), layout, layout ? &bf16 : nullptr)
            || !output.write(buffer.data(), bytes))
            return fail("cannot read, merge or write DiT projection at offset " + std::to_string(offset));
        position += bytes;
        ++done;
        if (done == 1 || done % 25 == 0 || done == groups.size())
            std::fprintf(stderr, "LoRA fusion %zu/%zu projections, %llu MiB written\n", done, groups.size(),
                static_cast<unsigned long long>(position / kMiB));
    }
    if (!copy_until(total))
        return fail("cannot copy DiT weights after final projection");
    output.close();
    if (!output || fsutil::file_size(error, temporary / kFusedBin) != total)
        return fail("incomplete DiT export");
    if (fingerprint != lora.export_key(error) || !error.empty())
        return fail("source files changed during DiT export");
    std::ofstream manifest(temporary / kFusedManifest, std::ios::binary);
    manifest << "origin " << origin << '\n'
             << fingerprint << "fused " << file_stamp(error, temporary / kFusedBin) << '\n';
    manifest.close();
    if (!error.empty() || !manifest)
        return fail("cannot finalize LoRA export manifest");
    if (fsutil::exists(error, target) || !error.empty())
        return fail("LoRA export destination is occupied");
    fsutil::rename(error, temporary, target);
    if (!error.empty())
        return false;
    stage.path.clear();
    return true;
}

bool Lora::use_exported_core(std::string& error, const std::string& directory)
{
    auto& lora = *impl_;
    const auto bin = fs::path(directory) / kFusedBin;
    const auto fingerprint = lora.export_key(error);
    if (!error.empty())
        return false;
    const auto expected = fingerprint + "fused " + file_stamp(error, bin) + "\n";
    if (!error.empty())
        return false;
    std::ifstream manifest(fs::path(directory) / kFusedManifest, std::ios::binary);
    char line[64] {};
    manifest.getline(line, sizeof(line));
    const std::string_view origin(line);
    constexpr std::string_view prefix = "origin bf16-minmax-401 ";
    const bool source_ok = lora.residuals.count(lora.core)
        ? origin.size() > prefix.size() && origin.substr(0, prefix.size()) == prefix
            && origin.find_first_not_of("0123456789", prefix.size()) == std::string_view::npos
        : origin == "origin native";
    std::string data(expected.size(), '\0');
    if (!source_ok || !manifest.read(data.data(), data.size()) || data != expected || manifest.peek() != EOF
        || fsutil::file_size(error, bin) != fsutil::file_size(error, lora.core_path + ".bin") || !error.empty())
    {
        error = "fused DiT core does not match model, adapters, strengths or manifest: " + directory;
        return false;
    }
    // Keep producer patches and bank identity. Only the core has been baked.
    lora.fused_path = bin.string();
    lora.patches.erase(lora.core);
    lora.residuals.erase(lora.core);
    lora.workspace.erase(lora.core);
    std::fprintf(stderr, "Using offline-fused DiT core %s\n", lora.fused_path.c_str());
    return true;
}

std::string Lora::weight_path(Component component, const std::string& original_bin_path) const
{
    return component == impl_->core && !impl_->fused_path.empty() ? impl_->fused_path : original_bin_path;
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
