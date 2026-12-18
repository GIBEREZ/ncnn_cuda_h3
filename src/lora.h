// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "memory_budget.h"
#include <mat.h>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace h3
{
struct LoraInput
{
    std::string path;
    float strength = 1.f;
};

class Lora
{
public:
    Lora(std::string& error, const std::vector<LoraInput>& inputs);
    ~Lora();

    bool configure(std::string& error, const std::string& model, bool reference);
    // Call after configure. The export contains the DiT core only. The adapter
    // remains the source for the scheduler and the independent modulation bank.
    bool export_core(std::string& error, const std::string& directory, const std::string& base_directory = {}) const;
    bool use_exported_core(std::string& error, const std::string& directory);
    std::string weight_path(Component component, const std::string& original_bin_path) const;
    int default_steps() const;
    bool simple_schedule() const;
    int pi_steps() const;
    float video_shift(float base, bool reference) const;
    uint64_t loading_workspace(Component component) const;
    // INT4 projections keep their base model unchanged. Each GPU layer retains
    // one concatenated pair of BF16 factors for the lifetime of its network.
    int residual_rank(Component component, const std::string& name) const;
    bool residual_factors(Component component, const std::string& name, ncnn::Mat& down, ncnn::Mat& up) const;
    // Pass a fresh, complete payload at its absolute file offset, after any storage tag.
    bool patch_weight(Component component, uint64_t offset, void* data, uint64_t bytes = 0) const;
    const std::string& modulation_key() const;

    bool make_modulations(std::string& error, const std::vector<float>& times, std::vector<ncnn::Mat>& values) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
}
