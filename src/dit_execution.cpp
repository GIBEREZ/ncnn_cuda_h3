// SPDX-License-Identifier: Apache-2.0
#include "dit_execution.h"
#include "models.h"
#include "tile_compute.h"
#include "weight_stream.h"
#include <command.h>
#include <net.h>
#include <cmath>
#include <cstdio>
#include <unordered_map>

namespace h3
{
namespace
{
using ncnn::CudaMat;

struct DeferredProjection
{
    const ncnn::Layer* gemm;
    std::vector<CudaMat> inputs;
};

// Slice(A * B + C, axis=1)[i] = A * Slice(B)[i] + Slice(C)[i].
// Here B is a small modulation table and C is one row broadcast over tokens.
// Using the graph's own Slice and Gemm preserves the bias and BF16 rounding.
bool defer_adaln(std::string& error, const ncnn::Layer& gemm, const ncnn::Layer& slice,
    const std::vector<CudaMat>& inputs, std::unordered_map<int, DeferredProjection>& pending, const ncnn::Option& opt)
{
    if (!pending.empty() || inputs.size() != 3 || slice.tops.size() != 6 || inputs[0].dims != 2 || inputs[1].dims != 2
        || inputs[2].dims != 2 || inputs[0].w != inputs[1].h || inputs[1].w != 6 * kDiTWidth
        || inputs[2].w != inputs[1].w || inputs[2].h != 1)
    {
        error = "unexpected AdaLN inputs at " + gemm.name;
        return false;
    }
    std::vector<CudaMat> table(6), bias(6);
    if (slice.forward({ inputs[1] }, table, opt) || slice.forward({ inputs[2] }, bias, opt))
    {
        error = "cannot split AdaLN parameters at " + slice.name;
        return false;
    }
    for (size_t j = 0; j < slice.tops.size(); ++j)
    {
        if (table[j].w != kDiTWidth || bias[j].w != kDiTWidth)
        {
            error = "invalid AdaLN slice width at " + slice.name;
            return false;
        }
        pending.emplace(slice.tops[j], DeferredProjection { &gemm, { inputs[0], table[j], bias[j] } });
    }
    return true;
}

bool row_gemm(std::string& error, const MemoryNode& node)
{
    return node.type == "Gemm" && node.outputs.size() == 1 && !node.integer(error, 2)
        && !node.integer(error, 4) && !node.integer(error, 11) && !node.integer(error, 14);
}

int region_length(std::string& error, const std::vector<MemoryNode>& nodes, size_t i)
{
    const auto& up = nodes[i];
    if (i + 1 >= nodes.size() || !row_gemm(error, up)) return 0;
    const auto& slice = nodes[i + 1];
    if (slice.type != "Slice" || slice.inputs != up.outputs || slice.integer(error, 1) != 1) return 0;

    if (up.name.compare(0, 6, "adaln_") == 0 && up.inputs.size() == 3 && !up.integer(error, 3)
        && !up.integer(error, 5) && !up.integer(error, 6) && slice.outputs.size() == 6)
        return 2;
    const auto projection = [&](const MemoryNode& n, int width, int depth) {
        return row_gemm(error, n) && n.inputs.size() == 1 && n.integer(error, 5)
            && n.integer(error, 8) == width && n.integer(error, 9) == depth;
    };
    if (i + 4 >= nodes.size() || slice.outputs.size() != 2 || !projection(up, 2 * kDiTFfnWidth, kDiTWidth))
        return 0;
    const auto& swish = nodes[i + 2];
    const auto& mul = nodes[i + 3];
    const auto& down = nodes[i + 4];
    if (swish.type != "Swish" || swish.inputs.size() != 1 || swish.inputs[0] != slice.outputs[1]
        || swish.outputs.size() != 1 || mul.type != "BinaryOp" || mul.integer(error, 0) != 2
        || mul.inputs.size() != 2 || mul.inputs[0] != slice.outputs[0] || mul.inputs[1] != swish.outputs[0]
        || !projection(down, kDiTWidth, kDiTFfnWidth) || down.inputs != mul.outputs)
        return 0;
    return 5;
}

// Unlike a recursive extractor, the H3 graph runs in file order. Reuse an
// input only if there are no other readers (including aliases from Split).
int forward_node(const ncnn::Layer& layer, std::vector<CudaMat>& in, std::vector<CudaMat>& out,
    const ncnn::Option& opt)
{
    if (layer.one_blob_only)
    {
        if (in.size() != 1 || out.size() != 1) return -1;
        auto& x = in.front();
        if (layer.support_inplace && x.refcount && NCNN_XADD(x.refcount, 0) == 1)
        {
            const int ret = layer.forward_inplace(x, opt);
            if (!ret) out[0] = x;
            return ret;
        }
        return layer.forward(x, out[0], opt);
    }
    // RotaryEmbed otherwise allocates outside the CUDA pool for every head group.
    if (layer.type == "RotaryEmbed" && !in.empty() && out.size() == 1)
    {
        out[0].create_like(in[0], opt.blob_cudaallocator);
        if (out[0].empty()) return -100;
    }
    return layer.forward(in, out, opt);
}
}

std::vector<unsigned char> find_dit_tiles(std::string& error, const MemoryGraph& graph)
{
    const auto& nodes = graph.nodes;
    std::vector<unsigned char> lengths(nodes.size());
    std::unordered_map<std::string, int> uses;
    for (size_t i = 0; i < nodes.size(); ++i)
        for (const auto& input : nodes[i].inputs)
        {
            const auto it = graph.producers.find(input);
            if (it == graph.producers.end() || it->second >= i)
            {
                error = "invalid DiT graph order at " + nodes[i].name;
                return {};
            }
            ++uses[input];
        }
    for (size_t i = 0; i < nodes.size();)
    {
        const int n = region_length(error, nodes, i);
        if (!error.empty()) return {};
        for (int k = 0; k + 1 < n; ++k)
            for (const auto& name : nodes[i + k].outputs)
                if (uses[name] != 1)
                {
                    error = "shared intermediate in DiT tile: " + name;
                    return {};
                }
        lengths[i] = static_cast<unsigned char>(n);
        i += n ? n : 1;
    }
    return lengths;
}

bool H3ModelSet::run_dit(std::string& error, Component component, const std::vector<ModelInput>& inputs,
    std::vector<ncnn::Mat>& outputs)
{
    if (component != Component::TransformerCore && component != Component::ReferenceTransformerCore)
    {
        error = "unexpected DiT component";
        return false;
    }
    auto* net = prepare(error, component);
    if (!net) return false;
    const auto& plan = memory_plan_.stages[size_t(component)];
    const auto& layers = net->layers();
    const auto& blobs = net->blobs();
    const auto& opt = net->opt;
    if (plan.tile_lengths.size() != layers.size() || plan.ffn_rows <= 0)
    {
        error = "DiT layer layout differs from the memory plan";
        return false;
    }
    std::vector<CudaMat> values(blobs.size());
    std::vector<int> consumers(blobs.size(), 0);
    for (const auto* layer : layers)
        for (int input : layer->bottoms) ++consumers[input];

    std::unordered_map<std::string, int> ports;
    for (int i : net->input_indexes()) ports.emplace(blobs[i].name, i);
    for (int i : net->output_indexes()) ports.emplace(blobs[i].name, i);
    for (const auto& input : inputs)
    {
        const auto it = ports.find(input.name);
        ncnn::Mat x;
        if (opt.use_fp16_storage && !input.fp32)
        {
            // The fixed modulation bank is always stored as BF16.
            ncnn::Mat fp32;
            if (input.value.elembits() == 16)
                ncnn::cast_bfloat16_to_float32(input.value, fp32);
            else
                fp32 = input.value;
            if (!fp32.empty() && fp32.elembits() == 32)
                ncnn::cast_float32_to_float16(fp32, x);
        }
        else if (opt.use_bf16_storage && !input.fp32 && input.value.elembits() == 32)
            ncnn::cast_float32_to_bfloat16(input.value, x);
        else
            x = input.value;
        if (it == ports.end() || x.empty())
        {
            error = std::string("invalid DiT input ") + input.name;
            return false;
        }
        values[it->second] = CudaMat(x, opt.blob_cudaallocator);
        if (values[it->second].empty())
        {
            error = std::string("cannot upload DiT input ") + input.name;
            return false;
        }
    }

    const size_t loads = weights_->stream_loads();
    std::unordered_map<int, DeferredProjection> pending;
    std::vector<CudaMat> in, out;
    for (size_t i = 0; i < layers.size();)
    {
        const auto& layer = *layers[i];
        if (layer.type == "Input")
        {
            ++i;
            continue;
        }
        const int region = plan.tile_lengths[i];
        const int length = region ? region : 1;
        if (size_t(length) > layers.size() - i)
        {
            error = "invalid tile at " + layer.name;
            return false;
        }
        const auto& tops = layers[i + length - 1]->tops;
        in.reserve(layer.bottoms.size());
        for (int b : layer.bottoms)
        {
            if (values[b].empty() && !pending.empty())
            {
                const auto it = pending.find(b);
                if (it != pending.end())
                {
                    const auto& p = it->second;
                    std::vector<CudaMat> projected(1);
                    if (p.gemm->forward(p.inputs, projected, opt) || projected[0].empty())
                    {
                        error = "deferred AdaLN projection failed at " + p.gemm->name;
                        return false;
                    }
                    values[b] = projected[0];
                    pending.erase(it);
                }
            }
            if (values[b].empty())
            {
                error = "missing DiT input " + blobs[b].name + " at " + layer.name;
                return false;
            }
            in.push_back(values[b]);
            if (--consumers[b] == 0) values[b].release();
        }
        if (region == 2 && plan.deferred_adaln)
        {
            if (!defer_adaln(error, layer, *layers[i + 1], in, pending, opt))
                return false;
            in.clear();
            i += length;
            continue;
        }
        out.resize(tops.size());
        if (region)
        {
            const int rows = region == 2 ? kAdaLNTileRows : plan.ffn_rows;
            if (!run_cuda_tiles(error, layers, i, region, in, out, rows, opt)) return false;
        }
        else if (const int ret = forward_node(layer, in, out, opt))
        {
            error = "DiT CUDA forward failed at " + layer.name + " (" + std::to_string(ret) + ")";
            return false;
        }
        // The normalized text and the two FP32 latent projections start
        // a new residual stream when they are concatenated.
        if (opt.use_fp16_storage && layer.name == "pack_modalities"
            && (out.size() != 1 || !scale_fp16_residual(out.front(), opt)))
        {
            error = "cannot scale FP16 DiT residuals";
            return false;
        }
        for (size_t j = 0; j < tops.size(); ++j)
        {
            if (j >= out.size() || out[j].empty())
            {
                error = "empty DiT output at " + layer.name;
                return false;
            }
            values[tops[j]] = out[j];
        }
        in.clear();
        out.clear();
        i += length;
    }

    if (!pending.empty())
    {
        error = "unconsumed deferred AdaLN projections";
        return false;
    }
    const size_t reads = weights_->stream_loads() - loads;
    std::fprintf(stderr, "DiT streamed Gemm loads: %zu (planned %zu)\n", reads, plan.streamed.size());
    if (reads != plan.streamed.size() || (memory_plan_.dit_residency == DitResidency::Required && reads))
    {
        error = "DiT projection load count differs from the streaming plan";
        return false;
    }
    outputs.clear();
    ncnn::CudaCompute cuda(gpu_);
    for (const char* name : { "video_velocity", "audio_velocity" })
    {
        const auto it = ports.find(name);
        ncnn::Mat y;
        if (it == ports.end() || cuda.Download_Device(values[it->second], y))
        {
            error = std::string("cannot download DiT output ") + name;
            return false;
        }
        if (opt.use_fp16_storage)
        {
            if (y.elembits() != 32 || y.dims != 2 || y.elempack != 1)
            {
                error = std::string("expected FP32 latent output at ") + name;
                return false;
            }
            const float* data = y;
            for (size_t i = 0; i < size_t(y.w) * y.h; ++i)
                if (!std::isfinite(data[i]))
                {
                    error = std::string("non-finite FP16 DiT result at ") + name;
                    return false;
                }
        }
        outputs.push_back(unpack_float32(error, y));
        if (!error.empty()) return false;
    }
    return true;
}
}
