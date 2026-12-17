// SPDX-License-Identifier: Apache-2.0
#include <cuda_runtime.h>
#include "snake.h"
#include <net.h>
#include <layer.h>
#include <modelbin.h>
#include <limits>

namespace h3
{
namespace
{
__global__ void snake_kernel(float* audio, const float* coeff, size_t plane, size_t stride, int channels)
{
    const size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x;
    if (i >= plane * channels) return;
    const int c = int(i / plane);
    float& sample = audio[c * stride + i % plane];
    const float wave = sinf(sample * coeff[c]);
    sample += wave * wave * coeff[channels + c];
}

class Snake final : public ncnn::Layer
{
public:
    using ncnn::Layer::forward_inplace;
    Snake()
    {
        one_blob_only = true;
        support_inplace = true;
        support_cuda = true;
    }

    int load_param(const ncnn::ParamDict& pd) override
    {
        channels_ = pd.get(0, 0);
        return channels_ > 0 && channels_ <= std::numeric_limits<int>::max() / 2 ? 0 : -1;
    }

    int load_model(const ncnn::ModelBin& mb) override
    {
        const ncnn::Mat coeff = mb.load(2 * channels_, 1);
        if (coeff.empty() || coeff.elemsize != 4) return -1;
        coeff_ = ncnn::CudaMat(coeff);
        return coeff_.empty() ? -100 : 0;
    }

    int forward_inplace(ncnn::CudaMat& audio, const ncnn::Option&) const override
    {
        if (audio.dims != 3 || audio.elemsize != 4 || audio.c != channels_ || audio.empty()) return -1;
        const size_t plane = size_t(audio.w) * audio.h;
        snake_kernel<<<(plane * channels_ + 255) / 256, 256>>>(static_cast<float*>(audio.gpu_data),
            static_cast<const float*>(coeff_.gpu_data), plane, audio.cstep, channels_);
        return cudaGetLastError() == cudaSuccess ? 0 : -1;
    }

private:
    int channels_ = 0;
    ncnn::CudaMat coeff_;
};
}
bool register_snake_layer(ncnn::Net& net)
{
    return net.register_custom_layer("Snake", [](void*) -> ncnn::Layer* { return new Snake; }) == 0;
}
}
