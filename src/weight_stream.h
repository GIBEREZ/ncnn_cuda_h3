// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "memory_budget.h"
#include <datareader.h>
#include <atomic>
#include <fstream>
#include <memory>
#include <mutex>

namespace ncnn { class Layer; class Net; class Option; }
namespace h3
{
class LoraResidual;
class ModelReader final : public ncnn::DataReader
{
public:
    ModelReader(const std::string& path, Component component, const StageMemory& stage, const Lora* lora);
    size_t read(void* dst, size_t bytes) const override;
    bool complete() const { return offset_ == length_ && !file_.fail(); }
    bool skip(const std::vector<WeightSpan>& spans);
    bool payload(const WeightSpan& span, void* dst, size_t bytes) const;
    int load_packed(ncnn::Layer& layer, const std::vector<WeightSpan>& spans) const;
    int load_residual(const std::string& name, std::shared_ptr<LoraResidual>& residual);
    uint64_t loaded_adapter_bytes() const { return loaded_adapter_bytes_; }
    size_t stream_loads() const { return stream_loads_.load(std::memory_order_relaxed); }
    void record_stream_load() const { stream_loads_.fetch_add(1, std::memory_order_relaxed); }
    const StageMemory& stage;

private:
    const Component component_;
    const Lora* lora_;
    uint64_t loaded_adapter_bytes_ = 0;
    mutable std::ifstream file_;
    mutable std::mutex mutex_;
    mutable std::atomic<size_t> stream_loads_ { 0 };
    mutable uint64_t offset_ = 0;
    uint64_t length_ = 0;
};
bool register_streamed_gemm(ncnn::Net& net, ModelReader& reader);
// A streamed projection stays alive across all tiles of this invocation. For
// resident layers the caller continues using source and owner remains empty.
bool pin_streamed_gemm(std::string& error, const ncnn::Layer& source, const ncnn::Option& opt,
    std::unique_ptr<ncnn::Layer>& owner);
}
