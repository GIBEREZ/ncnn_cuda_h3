// SPDX-License-Identifier: Apache-2.0
#include <cuda_runtime_api.h>
#include "models.h"
#include "runtime.h"
#include "lora.h"
#include "snake.h"
#include "vae_encoder.h"
#include "weight_stream.h"

#include <net.h>
#include <algorithm>
#include <cstdio>
#include <cmath>

namespace h3
{
const char* model_path(Component component)
{
    switch (component)
    {
    case Component::Vision:
        return "vision/vision_encoder";
    case Component::Text:
        return "text_encoder/text_encoder";
    case Component::VideoEncoder:
        return "vae/encoder_spatial";
    case Component::TemporalVideoEncoder:
        return "vae/encoder_temporal";
    case Component::VideoDecoder:
        return "vae/decoder";
    case Component::AudioEncoder:
        return "audio_vae/encoder";
    case Component::AudioDecoder:
        return "audio_vae/decoder";
    case Component::TransformerCore:
        return "transformer/fl2va/transformer-core";
    case Component::ReferenceTransformerCore:
        return "transformer/ref2va/transformer-core";
    case Component::Modulations:
        return "transformer/fl2va/fixed-build/modulations";
    case Component::ReferenceModulations:
        return "transformer/ref2va/fixed-build/modulations";
    case Component::Count:
        break;
    }
    return "";
}

bool model_bf16(Component component)
{
    return component == Component::Text || component == Component::TransformerCore
        || component == Component::ReferenceTransformerCore || component == Component::Modulations
        || component == Component::ReferenceModulations;
}

H3ModelSet::H3ModelSet(std::string& error, const std::string& directory, int gpu)
    : directory_(directory), gpu_(gpu < 0 ? 0 : gpu)
{
    // The current ncnn-cuda extractor always creates its compute context on logical GPU 0.
    if (gpu_ != 0)
    {
        error = "ncnn-cuda requires logical device 0. Select the device using CUDA_VISIBLE_DEVICES before launch.";
        return;
    }
    cudaDeviceProp info {};
    auto status = cudaSetDevice(gpu_);
    if (status == cudaSuccess) status = cudaGetDeviceProperties(&info, gpu_);
    if (status != cudaSuccess)
        error = std::string("cannot initialize CUDA: ") + cudaGetErrorString(status);
    else
        std::fprintf(stderr, "CUDA %d: %s (SM %d.%d)\n", gpu_, info.name, info.major, info.minor);
}

H3ModelSet::~H3ModelSet() = default;

void H3ModelSet::set_memory_plan(MemoryPlan plan)
{
    // Fully resident cores hold no pointers into streamed spans. Their weights
    // are immutable across requests in one session, even when tile sizes change.
    const auto core = size_t(loaded_);
    if ((loaded_ != Component::TransformerCore && loaded_ != Component::ReferenceTransformerCore)
        || !plan.stages[core].used || !memory_plan_.stages[core].streamed.empty() || !plan.stages[core].streamed.empty()
        || memory_plan_.stages[core].resident != plan.stages[core].resident)
        release();
    memory_plan_ = std::move(plan);
}

void H3ModelSet::release()
{
    net_.reset();
    weights_.reset();
    dit_pool_.reset();
    loaded_ = Component::Count;
}

ncnn::Net* H3ModelSet::prepare(std::string& error, Component component)
{
    if (net_ && loaded_ == component) return net_.get();
    release();
    const std::string base = directory_ + "/" + model_path(component);
    const auto& stage = memory_plan_.stages[size_t(component)];
    const auto bin = base + ".ncnn.bin";
    const auto weights = lora_ ? lora_->weight_path(component, bin) : bin;
    auto reader = std::make_unique<ModelReader>(weights, component, stage, lora_);
    auto net = std::make_unique<ncnn::Net>();
    auto& opt = net->opt;
    opt.use_cuda = true;
    opt.use_vulkan_compute = false;
    opt.use_packing_layout = false;
    opt.use_fp16_packed = opt.use_fp16_storage = opt.use_fp16_arithmetic = false;
    opt.use_bf16_packed = false;
    opt.use_bf16_storage = model_bf16(component);
    opt.use_int8_inference = opt.use_int8_storage = opt.use_int8_arithmetic = true;
    // ncnn-cuda shares a small stream-ordered pool across extractors. In
    // particular, SDPA can release scratch instead of retaining it per block.
    opt.use_local_pool_allocator = true;
    if (!stage.tile_lengths.empty())
    {
        // A stage-local pool can retain reusable tile buffers across weight
        // uploads without holding them through VAE decoding. This threshold
        // is a cache limit at synchronization points, not an extra allocation.
        auto pool = std::make_unique<ncnn::CudaAllocator>();
        if (!pool->create(gpu_, std::min(stage.live_peak, 1024 * kMiB)))
            dit_pool_ = std::move(pool);
        opt.blob_cudaallocator = dit_pool_ ? dit_pool_.get() : ncnn::CudaAllocator::get_device_pool(gpu_);
        opt.workspace_cudaallocator = opt.blob_cudaallocator;
        if (!opt.workspace_cudaallocator)
        {
            error = "CUDA memory pools are unavailable for tiled DiT execution";
            return nullptr;
        }
    }
    opt.use_winograd_convolution = false;
    opt.lightmode = true;
    std::fprintf(stderr, "Loading %s (%s, %zu streamed Gemm layers, %zu W8A8, %zu INT4)\n", model_path(component),
        opt.use_bf16_storage ? "BF16" : "FP32", stage.streamed.size(), stage.w8a8, stage.int4);
    if (!register_streamed_gemm(*net, *reader)
        || ((component == Component::AudioEncoder || component == Component::AudioDecoder) && !register_snake_layer(*net)))
    {
        error = "cannot register CUDA layers for " + base;
        return nullptr;
    }
    const auto param = base + ".ncnn.param";
    const bool ok = component == Component::TemporalVideoEncoder
        ? load_temporal_encoder_param(error, *net, param) : net->load_param(param.c_str()) == 0;
    if (!ok || !opt.use_cuda)
    {
        if (error.empty()) error = "cannot load CUDA graph " + param;
        return nullptr;
    }
    for (const auto* layer : net->layers())
    {
        if (layer->type != "Input" && !layer->support_cuda)
        {
            error = "missing CUDA implementation for " + layer->type + " (" + layer->name + ")";
            return nullptr;
        }
    }
    if (reader->loaded_adapter_bytes() != stage.adapter_bytes)
    {
        error = "loaded INT4 LoRA factors differ from the memory plan for " + base;
        return nullptr;
    }
    if (net->load_model(*reader) || !reader->complete())
    {
        error = "cannot load all CUDA model weights from " + weights;
        return nullptr;
    }
    weights_ = std::move(reader);
    net_ = std::move(net);
    loaded_ = component;
    return net_.get();
}

ncnn::Mat unpack_float32(std::string& error, const ncnn::Mat& value)
{
    ncnn::Mat result;
    if (value.elembits() == 16)
        ncnn::cast_bfloat16_to_float32(value, result);
    else
        result = value;
    if (result.empty() || result.elembits() != 32 || result.elempack != 1)
    {
        error = "expected pack1 FP32/BF16 output";
        return {};
    }
    return result;
}

bool run_model(std::string& error, const ncnn::Net& net, const std::vector<ModelInput>& inputs,
    const std::vector<const char*>& names, std::vector<ncnn::Mat>& outputs)
{
    auto ex = net.create_extractor();
    for (const auto& input : inputs)
    {
        ncnn::Mat value;
        if (net.opt.use_bf16_storage && !input.fp32 && input.value.elembits() == 32)
            ncnn::cast_float32_to_bfloat16(input.value, value);
        else
            value = input.value;
        if (value.empty() || ex.input(input.name, value))
        {
            error = std::string("cannot bind CUDA input ") + input.name;
            return false;
        }
    }
    outputs.clear();
    for (const char* name : names)
    {
        ncnn::Mat value;
        if (ex.extract(name, value) || value.empty())
        {
            error = std::string("cannot extract CUDA output ") + name;
            return false;
        }
        outputs.push_back(unpack_float32(error, value));
        if (!error.empty()) return false;
    }
    return true;
}
}
