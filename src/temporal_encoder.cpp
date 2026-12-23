// SPDX-License-Identifier: Apache-2.0
#include <cuda_runtime_api.h>
#include "models.h"
#include "shape_memory.h"

#include <layer.h>
#include <net.h>
#include <memory>

namespace h3
{
namespace
{
// The temporal VAE reshapes D into the batch axis only for GroupNorm.
// CudaMat has no batch axis, so keep D and normalize one strided CHW view
// at a time. The CUDA layer owns the shared affine weights for all frames.
class FrameGroupNorm : public ncnn::Layer
{
public:
    FrameGroupNorm() : norm_(ncnn::create_layer_cuda("GroupNorm"))
    {
        one_blob_only = support_inplace = support_cuda = true;
        support_bf16_storage = support_fp16_storage = true;
    }

    int load_param(const ncnn::ParamDict& params) override
    {
        return norm_ ? norm_->load_param(params) : -1;
    }

    int load_model(const ncnn::ModelBin& weights) override { return norm_->load_model(weights); }

    int forward_inplace(ncnn::CudaMat& volume, const ncnn::Option& opt) const override
    {
        if (volume.empty() || !volume.gpu_data || volume.dims != 4)
            return -1;
        ncnn::CudaMat frame = volume;
        frame.dims = 3;
        frame.d = 1;
        const size_t plane_bytes = (size_t)volume.w * volume.h * volume.elemsize;
        for (int t = 0; t < volume.d; ++t)
        {
            // Keep cstep equal to the stride of an entire channel in the volume.
            frame.gpu_data = static_cast<unsigned char*>(volume.gpu_data) + t * plane_bytes;
            frame.alloc_bytes = volume.alloc_bytes - t * plane_bytes;
            const int ret = norm_->forward_inplace(frame, opt);
            if (ret != 0)
                return ret;
        }
        return 0;
    }

    int forward(const ncnn::CudaMat& input, ncnn::CudaMat& output, const ncnn::Option& opt) const override
    {
        output.create_like(input, opt.blob_cudaallocator);
        if (output.empty())
            return -100;
        const size_t bytes = (size_t)input.w * input.h * input.d * input.elemsize;
        if (cudaMemcpy2DAsync(output.gpu_data, output.cstep * output.elemsize, input.gpu_data,
                input.cstep * input.elemsize, bytes, input.c, cudaMemcpyDeviceToDevice, cudaStreamLegacy) != cudaSuccess)
            return -1;
        return forward_inplace(output, opt);
    }

private:
    std::unique_ptr<ncnn::Layer> norm_;
};
DEFINE_LAYER_CREATOR(FrameGroupNorm)
}

bool load_temporal_encoder_param(std::string& error, ncnn::Net& net, const std::string& param_path)
{
    const auto graph = read_memory_graph(error, param_path);
    if (!graph)
        return false;

    // Restrict these overrides to this network, and only when every Reshape
    // and GroupNorm belongs to the exporter's exact frame-wise triplet.
    const auto& nodes = graph->nodes;
    for (size_t i = 0; i < nodes.size(); ++i)
    {
        const auto& before = nodes[i];
        if (before.type != "Reshape" && before.type != "GroupNorm")
            continue;
        if (i + 2 >= nodes.size() || before.type != "Reshape" || nodes[i + 1].type != "GroupNorm"
            || nodes[i + 2].type != "Reshape" || before.inputs.size() != 1 || before.outputs.size() != 1
            || before.outputs != nodes[i + 1].inputs || nodes[i + 1].outputs.size() != 1
            || nodes[i + 1].outputs != nodes[i + 2].inputs || nodes[i + 2].outputs.size() != 1
            || before.parameters != std::map<int, std::string>{{6, "0w,0h,0d,0c"}, {13, "1"}}
            || nodes[i + 2].parameters != std::map<int, std::string>{{6, "0w,0h,0n,0c"}, {12, "1"}})
        {
            error = "unsupported temporal VAE normalization layout at " + before.name;
            return false;
        }
        i += 2;
    }
    if (net.register_custom_layer("Reshape", [](void*) { return ncnn::create_layer_cuda("Noop"); }) != 0
        || net.register_custom_layer("GroupNorm", FrameGroupNorm_layer_creator) != 0
        || net.load_param(param_path.c_str()) != 0)
    {
        error = "cannot load temporal VAE with frame-wise CUDA GroupNorm";
        return false;
    }
    return true;
}
}
