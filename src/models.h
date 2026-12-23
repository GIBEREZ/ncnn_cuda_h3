// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <mat.h>
#include "memory_budget.h"
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace ncnn
{
class Net;
}

namespace h3
{
class ModelReader;
class Lora;
struct ModelInput;

class H3ModelSet
{
public:
    H3ModelSet(std::string& error, const std::string& directory, int gpu);
    ~H3ModelSet();

    const std::string& directory() const
    {
        return directory_;
    }
    int device() const { return gpu_; }
    ncnn::Net* prepare(std::string& error, Component component);
    bool run_dit(std::string& error, Component component, const std::vector<ModelInput>& inputs,
        std::vector<ncnn::Mat>& outputs);
    void release();
    void set_lora(const Lora* lora)
    {
        if (lora_ != lora)
            release();
        lora_ = lora;
    }
    const Lora* lora() const { return lora_; }
    void set_memory_plan(MemoryPlan plan);

private:
    std::string directory_;
    int gpu_;
    const Lora* lora_ = nullptr;
    MemoryPlan memory_plan_ {};
    Component loaded_ = Component::Count;
    std::unique_ptr<ncnn::CudaAllocator> dit_pool_;
    std::unique_ptr<ModelReader> weights_;
    std::unique_ptr<ncnn::Net> net_;
};

struct ModelInput
{
    const char* name;
    ncnn::Mat value;
    bool fp32 = false;
};

bool run_model(std::string& error, const ncnn::Net& net, const std::vector<ModelInput>& inputs,
    const std::vector<const char*>& names, std::vector<ncnn::Mat>& outputs);
bool load_temporal_encoder_param(std::string& error, ncnn::Net& net, const std::string& param_path);
ncnn::Mat unpack_float32(std::string& error, const ncnn::Mat& value);
}
