// SPDX-License-Identifier: Apache-2.0
#include <cuda_runtime_api.h>

#include "vae_encoder.h"
#include "scheduler.h"
#include "shape_memory.h"
#include "vae_tiles.h"

#include <layer.h>
#include <net.h>

#include <algorithm>
#include <cmath>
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

float round_half(float value)
{
    if (value == 0.f || !std::isfinite(value))
        return value;
    const int exp = std::max(-14, std::ilogb(value)) - 10;
    return std::ldexp(std::nearbyint(std::ldexp(value, -exp)), exp);
}

ncnn::Mat encode_video_clip(std::string& error, const ncnn::Net& net, const std::vector<ncnn::Mat>& frames, int start,
    int frame_count, int clip_frames)
{
    const int width = frames[0].w / kSpatialScale, height = frames[0].h / kSpatialScale;
    const int latent_frames = (clip_frames + kVaeTemporalScale - 1) / kVaeTemporalScale;
    const auto horizontal = split_tiles(width), vertical = split_tiles(height);
    std::vector<ncnn::Mat> tiles;
    for (const auto& y : vertical)
        for (const auto& x : horizontal)
        {
            const int sx = x.start * kSpatialScale, sy = y.start * kSpatialScale;
            const int w = x.size * kSpatialScale, h = y.size * kSpatialScale;
            ncnn::Mat input = clip_frames == 1 ? ncnn::Mat(w, h, 3) : ncnn::Mat(w, h, clip_frames, 3);
            if (input.empty())
            {
                error = "cannot allocate video encoder input";
                return {};
            }
            for (int t = 0; t < clip_frames; t++)
            {
                const ncnn::Mat& frame = frames[std::min(start + t, frame_count - 1)];
                for (int c = 0; c < 3; c++)
                {
                    ncnn::Mat channel = input.channel(c).depth(t);
                    for (int yy = 0; yy < input.h; yy++)
                    {
                        const unsigned char* src = frame.row<unsigned char>(sy + yy) + sx * 3;
                        float* dest = channel.row(yy);
                        for (int xx = 0; xx < input.w; xx++)
                            dest[xx] = (src[xx * 3 + c] / 255.f - kPixelMean[c]) / kPixelStd[c];
                    }
                }
            }
            std::vector<ncnn::Mat> outputs;
            if (!run_model(error, net, { { "in0", input } }, { "out0" }, outputs))
                return {};
            const ncnn::Mat& tile = outputs[0];
            if (tile.w != x.size || tile.h != y.size || tile.d != latent_frames || tile.c != 2 * kVideoLatentChannels)
            {
                error = "unexpected video encoder output shape";
                return {};
            }
            tiles.push_back(tile);
        }

    ncnn::Mat posterior(width, height, latent_frames, 2 * kVideoLatentChannels);
    if (posterior.empty())
    {
        error = "cannot allocate video conditioning moments";
        return {};
    }
    copy_tiles(posterior, horizontal, vertical, tiles, 1);
    return posterior;
}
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

ncnn::Mat encode_video(std::string& error, H3ModelSet& models, const std::vector<ncnn::Mat>& frames)
{
    const bool spatial = frames.size() == 1;
    const auto* net = models.prepare(error, spatial ? Component::VideoEncoder : Component::TemporalVideoEncoder);
    if (!net)
        return {};

    const int available = (int)frames.size();
    const int aligned = std::max(1, (available - kVaeTailFrames) / kVaeClipFrames) * kVaeClipFrames + kVaeTailFrames;
    const int frame_count = spatial ? 1 : std::min(available, aligned);
    const int chunks = spatial ? 1 : (frame_count + kVaeClipFrames - 1) / kVaeClipFrames;
    const int width = frames[0].w / kSpatialScale, height = frames[0].h / kSpatialScale;
    const int latent_frames = spatial ? 1 : (chunks - 1) * kVaeClipLatents + kVaeTailLatents;
    const int channel_size = width * height * latent_frames;
    ncnn::Mat latent(width, height, latent_frames, kVideoLatentChannels);
    if (latent.empty())
    {
        error = "cannot allocate video conditioning latents";
        return {};
    }

    GaussianNoise noise(42);
    std::vector<float> samples((size_t)channel_size * kVideoLatentChannels);
    noise.fill(samples.data(), samples.size());
    for (int chunk = 0; chunk < chunks; chunk++)
    {
        const ncnn::Mat posterior
            = encode_video_clip(error, *net, frames, chunk * kVaeClipFrames, frame_count, spatial ? 1 : kVaeClipFrames);
        if (posterior.empty())
            return {};
        const int start = chunk * kVaeClipLatents * width * height;
        const int count = std::min(channel_size - start, posterior.d * width * height);
        for (int c = 0; c < kVideoLatentChannels; c++)
        {
            const float* mean = posterior.channel(c);
            const float* logvar = posterior.channel(c + kVideoLatentChannels);
            float* output = latent.channel(c);
            for (int i = 0; i < count; i++)
            {
                const float value = mean[i]
                    + std::exp(0.5f * std::clamp(logvar[i], -30.f, 20.f))
                        * samples[(size_t)c * channel_size + start + i];
                output[start + i] = (round_half(value) - kVideoLatentMean[c]) / kVideoLatentStd[c];
            }
        }
    }
    return latent;
}
}
