// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "shape_memory.h"

namespace h3
{
// Match the actual ncnn graph without changing its parameters or weight order.
std::vector<unsigned char> find_dit_tiles(std::string& error, const MemoryGraph& graph);
}
