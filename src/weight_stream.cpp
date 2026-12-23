// SPDX-License-Identifier: Apache-2.0
#include <cuda_fp16.h>
#include "weight_stream.h"
#include "lora.h"
#include "lora_residual.h"
#include <gemm_cuda.h>
#include <array>
#include <modelbin.h>
#include <net.h>
#include <cstdio>
#include <climits>
#include <memory>
#include <new>

namespace h3
{
ModelReader::ModelReader(const std::string& path, Component component, const StageMemory& plan, const Lora* lora)
    : stage(plan), component_(component), lora_(lora), file_(path, std::ios::binary | std::ios::ate)
{
    if (file_)
    {
        length_ = static_cast<uint64_t>(file_.tellg());
        file_.seekg(0);
    }
}

size_t ModelReader::read(void* dst, size_t bytes) const
{
    if (bytes > length_ - offset_ || !file_.read(static_cast<char*>(dst), bytes)) return 0;
    if (lora_ && !lora_->patch_weight(component_, offset_, dst, bytes)) return 0;
    offset_ += bytes;
    return bytes;
}

bool ModelReader::skip(const std::vector<WeightSpan>& spans)
{
    // Packed B starts immediately. Floating and legacy INT8 B have a 4-byte tag.
    if (spans.empty() || spans.front().offset != offset_ + (spans.front().packed_int4 ? 0 : 4)) return false;
    uint64_t end = offset_;
    for (const auto& span : spans)
    {
        if (span.offset < end || (span.offset != end && span.offset - end != 4)
            || span.offset > length_ || span.bytes > length_ - span.offset)
            return false;
        end = span.offset + span.bytes;
    }
    offset_ = end;
    return bool(file_.seekg(static_cast<std::streamoff>(offset_)));
}

bool ModelReader::payload(const WeightSpan& span, void* dst, size_t bytes) const
{
    // The sequential load has finished. Each extractor can now request projections by offset.
    std::lock_guard<std::mutex> lock(mutex_);
    if (span.offset > length_ || bytes > length_ - span.offset || bytes > span.bytes) return false;
    file_.seekg(static_cast<std::streamoff>(span.offset));
    if (!file_.read(static_cast<char*>(dst), bytes)) return false;
    return !lora_ || lora_->patch_weight(component_, span.offset, dst, bytes);
}

int ModelReader::load_packed(ncnn::Layer& layer, const std::vector<WeightSpan>& spans) const
{
    // skip() already checked these bounds. Keep B, the optional C header
    // and the scales together so ModelBin can read the original ncnn layout.
    const uint64_t start = spans.front().offset;
    const size_t bytes = spans.back().offset + spans.back().bytes - start;
    std::unique_ptr<unsigned char[]> data(new (std::nothrow) unsigned char[bytes]);
    if (!data) return -100;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        file_.seekg(static_cast<std::streamoff>(start));
        if (!file_.read(reinterpret_cast<char*>(data.get()), bytes)) return -1;
    }
    if (lora_)
    {
        for (const auto& span : spans)
            if (!lora_->patch_weight(component_, span.offset, data.get() + (span.offset - start), span.bytes))
                return -1;
    }

    // The bounded reader lets ncnn reference packed bytes without a second
    // copy. Gemm_cuda uploads them synchronously before load_model returns.
    const unsigned char* cursor = data.get();
    const ncnn::DataReaderFromMemory reader(cursor, bytes);
    const ncnn::ModelBinFromDataReader mb(reader);
    const int ret = layer.load_model(mb);
    if (ret) return ret;
    return cursor == data.get() + bytes ? 0 : -1;
}

int ModelReader::load_residual(const std::string& name, std::shared_ptr<LoraResidual>& residual)
{
    residual.reset();
    if (!lora_ || !lora_->residual_rank(component_, name)) return 0;
    ncnn::Mat down, up;
    if (!lora_->residual_factors(component_, name, down, up))
    {
        std::fprintf(stderr, "Invalid low-rank factors at %s\n", name.c_str());
        return -1;
    }
    residual = std::make_shared<LoraResidual>();
    const int ret = residual->load(down, up);
    if (!ret) loaded_adapter_bytes_ += 2 * (uint64_t(down.w) * down.h + uint64_t(up.w) * up.h);
    return ret;
}

namespace
{
// The source is BF16, including after offline LoRA fusion. Convert the
// payload in place to avoid staging a full FP32 projection for each read.
void bf16_to_fp16(ncnn::Mat& matrix)
{
    static const auto table = [] {
        std::array<uint16_t, 65536> entries {};
        for (size_t i = 0; i < entries.size(); ++i)
            entries[i] = __half_as_ushort(__float2half_rn(ncnn::bfloat16_to_float32(uint16_t(i))));
        return entries;
    }();
    uint16_t* values = matrix;
    for (int i = 0; i < matrix.w; ++i)
        values[i] = table[values[i]];
}

// For an aligned BF16 B matrix the standard model reader would first expand
// to FP32 and Gemm_cuda would immediately narrow it again. Bias still uses
// the standard reader, including any precision conversion it requires.
class NativeB final : public ncnn::ModelBin
{
public:
    NativeB(ModelReader& reader, const ncnn::ModelBin& fallback) : reader_(reader), fallback_(fallback) {}
    ncnn::Mat load(int w, int type) const override
    {
        if (!first_) return fallback_.load(w, type);
        first_ = false;
        uint32_t tag = 0;
        if (type || w <= 0 || w % 2 || reader_.read(&tag, 4) != 4 || tag != 0x01348b83u) return {};
        ncnn::Mat t(w, size_t(2));
        if (t.empty() || reader_.read(t.data, w * size_t(2)) != w * size_t(2)) return {};
        if (reader_.stage.fp16) bf16_to_fp16(t);
        return t;
    }

private:
    ModelReader& reader_;
    const ncnn::ModelBin& fallback_;
    mutable bool first_ = true;
};

// Keep the model's packed Gemm untouched. Compute the low-rank update
// from the original input before the caller consumes the projection.
class AdaptedGemm : public ncnn::Gemm_cuda
{
public:
    std::shared_ptr<LoraResidual> residual;

    int forward(const ncnn::CudaMat& x, ncnn::CudaMat& y, const ncnn::Option& opt) const override
    {
        const int ret = Gemm_cuda::forward(x, y, opt);
        return ret || !residual ? ret : residual->add(x, y, opt);
    }

    int forward(const std::vector<ncnn::CudaMat>& x, std::vector<ncnn::CudaMat>& y,
        const ncnn::Option& opt) const override
    {
        const int ret = Gemm_cuda::forward(x, y, opt);
        return ret || !residual ? ret : residual->add(x[0], y[0], opt);
    }
};

class StreamedGemm final : public AdaptedGemm
{
public:
    explicit StreamedGemm(ModelReader& reader) : reader_(reader) {}

    int load_param(const ncnn::ParamDict& pd) override
    {
        const auto it = reader_.stage.streamed.find(name);
        if (it != reader_.stage.streamed.end())
        {
            spans_ = &it->second;
            params_ = pd;
        }
        const int ret = Gemm_cuda::load_param(pd);
        return ret ? ret : reader_.load_residual(name, residual);
    }

    int load_model(const ncnn::ModelBin& mb) override
    {
        if (reader_.stage.native_bf16.count(name)) return Gemm_cuda::load_model(NativeB(reader_, mb));
        if (!spans_) return Gemm_cuda::load_model(mb);
        if (constantA || !constantB || spans_->empty()
            || (quantize_term >= 400) != spans_->front().packed_int4 || !reader_.skip(*spans_))
        {
            std::fprintf(stderr, "Invalid streamed Gemm offsets at %s\n", name.c_str());
            return -1;
        }
        return 0;
    }

    int create_pipeline(const ncnn::Option& opt) override
    {
        if (!spans_) return Gemm_cuda::create_pipeline(opt);
        // Net applies layer-specific precision masks (notably 31=4 at the
        // FP32 latent projections) during pipeline creation, not forward.
        bf16_storage_ = opt.use_bf16_storage;
        fp16_storage_ = opt.use_fp16_storage;
        return 0;
    }

    int forward(const ncnn::CudaMat& input, ncnn::CudaMat& output, const ncnn::Option& opt) const override
    {
        if (!spans_) return AdaptedGemm::forward(input, output, opt);
        AdaptedGemm layer;
        const int ret = prepare(layer, opt);
        return ret ? ret : layer.forward(input, output, opt);
    }

    int forward(const std::vector<ncnn::CudaMat>& inputs, std::vector<ncnn::CudaMat>& outputs,
        const ncnn::Option& opt) const override
    {
        if (!spans_) return AdaptedGemm::forward(inputs, outputs, opt);
        AdaptedGemm layer;
        const int ret = prepare(layer, opt);
        return ret ? ret : layer.forward(inputs, outputs, opt);
    }

    bool streamed() const { return spans_ != nullptr; }

    int prepare(AdaptedGemm& layer, ncnn::Option opt) const
    {
        reader_.record_stream_load();
        layer.residual = residual;
        opt.use_bf16_storage = bf16_storage_;
        opt.use_fp16_storage = fp16_storage_;
        if (layer.load_param(params_)) return -1;
        layer.alpha = alpha; // include the loaded network's FP16 residual scaling
        if (spans_->front().packed_int4)
        {
            const int ret = reader_.load_packed(layer, *spans_);
            if (ret) std::fprintf(stderr, "Cannot load packed Gemm %s\n", name.c_str());
            return ret ? ret : layer.create_pipeline(opt);
        }
        const size_t count = 1 + (constantC && constant_broadcast_type_C != -1) + (quantize_term == 2);
        if (spans_->size() != count) return -1;
        // Keep native BF16 B on its way to CUDA. Bias and the legacy INT8 scale are FP32.
        ncnn::Mat storage[3];
        for (size_t i = 0; i < count; ++i)
        {
            const auto& span = (*spans_)[i];
            const bool bf16 = span.tag == 0x01348b83u;
            const bool fp16 = span.tag == 0x01306b47u;
            const size_t size = span.tag == 0x000d4b38u ? 1u : (bf16 || fp16 ? 2u : 4u);
            if (!span.elements || span.elements > INT_MAX) return -1;
            auto& t = storage[i];
            t.create(int(span.elements), size);
            if (t.empty() || !reader_.payload(span, t.data, size * span.elements))
            {
                std::fprintf(stderr, "Cannot load streamed Gemm %s tensor %zu\n", name.c_str(), i);
                return -1;
            }
            if (bf16 && i == 0 && opt.use_fp16_storage && !opt.use_bf16_storage)
                bf16_to_fp16(t);
            else if (bf16 && (i != 0 || !opt.use_bf16_storage))
                t = ncnn::Mat::from_bfloat16(t, t.w);
            if (fp16 && (i != 0 || !opt.use_fp16_storage || opt.use_bf16_storage))
                t = ncnn::Mat::from_float16(t, t.w);
        }
        const ncnn::ModelBinFromMatArray mb(storage);
        const int ret = layer.load_model(mb);
        return ret ? ret : layer.create_pipeline(opt);
    }

private:
    ModelReader& reader_;
    bool bf16_storage_ = false;
    bool fp16_storage_ = false;
    const std::vector<WeightSpan>* spans_ = nullptr;
    ncnn::ParamDict params_;
};
}

bool pin_streamed_gemm(std::string& error, const ncnn::Layer& source, const ncnn::Option& opt,
    std::unique_ptr<ncnn::Layer>& owner)
{
    owner.reset();
    const auto* projection = dynamic_cast<const StreamedGemm*>(&source);
    if (!projection || !projection->streamed()) return true;
    auto layer = std::make_unique<AdaptedGemm>();
    if (projection->prepare(*layer, opt))
    {
        error = "cannot load tiled projection " + source.name;
        return false;
    }
    owner = std::move(layer);
    return true;
}

bool register_streamed_gemm(ncnn::Net& net, ModelReader& reader)
{
    if (reader.stage.streamed.empty() && reader.stage.native_bf16.empty() && !reader.stage.adapter_bytes) return true;
    return net.register_custom_layer("Gemm", [](void* userdata) -> ncnn::Layer* {
        return new StreamedGemm(*static_cast<ModelReader*>(userdata));
    }, nullptr, &reader) == 0;
}
}
