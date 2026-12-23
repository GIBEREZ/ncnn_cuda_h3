// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "memory_budget.h"
#include <cstdint>
#include <string>

namespace h3
{
struct RuntimeConfig
{
    std::string model = "model/h3";
    int gpu = -1;
    int bake_modulations = -1;
    uint64_t ram_budget = 0;
    uint64_t vram_budget = 0;
    bool estimate_memory = false;
    bool dit_fp16 = false;
    DitResidency dit_residency = DitResidency::Auto;
    std::string export_lora, fused_lora, lora_base;
};

struct MemorySnapshot
{
    uint64_t ram_available = 0;
    uint64_t process_resident = 0;
    uint64_t process_anonymous = 0;
    uint64_t vram_available = 0;
    uint64_t device_usage = 0;
    uint64_t device_budget = 0;
};
MemorySnapshot query_memory(std::string& error, int device);
uint64_t process_resident_memory();
bool check_ram_headroom(std::string& error, uint64_t budget, uint64_t bytes, const char* stage);
}
