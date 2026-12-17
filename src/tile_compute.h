// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <layer.h>
#include <mat.h>
#include <cstddef>
#include <string>
#include <vector>

namespace h3
{
// The graph matcher verifies the order, axes and private intermediate edges.
// Only the first input is tiled. The result has the original graph's row order.
bool run_cuda_tiles(std::string& error, const std::vector<ncnn::Layer*>& layers, size_t begin, size_t length,
    const std::vector<ncnn::CudaMat>& inputs, std::vector<ncnn::CudaMat>& outputs, int tile_rows, const ncnn::Option& opt);
}
