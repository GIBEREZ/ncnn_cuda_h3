// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "memory_budget.h"
#include <datareader.h>
#include <fstream>
#include <mutex>

namespace ncnn { class Layer; class Net; }
namespace h3
{
class ModelReader final : public ncnn::DataReader
{
public:
    ModelReader(const std::string& path, Component component, const StageMemory& stage, const Lora* lora);
    size_t read(void* dst, size_t bytes) const override;
    bool complete() const { return offset_ == length_ && !file_.fail(); }
    bool skip(const std::vector<WeightSpan>& spans);
    bool payload(const WeightSpan& span, void* dst, size_t bytes) const;
    int load_packed(ncnn::Layer& layer, const std::vector<WeightSpan>& spans) const;
    const StageMemory& stage;

private:
    const Component component_;
    const Lora* lora_;
    mutable std::ifstream file_;
    mutable std::mutex mutex_;
    mutable uint64_t offset_ = 0;
    uint64_t length_ = 0;
};
bool register_streamed_gemm(ncnn::Net& net, ModelReader& reader);
}
