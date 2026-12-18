// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "shape_memory.h"

namespace h3
{
struct DitMemoryUsage
{
    // Bytes. The peak includes operator scratch only while that operator is
    // active. Resident/streamed weights and driver reserves are budgeted separately.
    uint64_t peak = 0;
    uint64_t scratch = 0;
    uint64_t quant_scratch = 0;
    uint64_t adaln_peak = 0;
    uint64_t ffn_peak = 0;
    std::string peak_layer;
};

// rows includes reference, text, video and audio tokens. An unknown audio
// count (zero) uses the non-text row count as a bound on each latent input.
DitMemoryUsage estimate_dit_memory(std::string& error, const MemoryGraph& graph,
    const std::vector<unsigned char>& tile_lengths, uint64_t rows, uint64_t text_rows, int ffn_rows, bool w4a8,
    uint64_t audio_rows = 0, bool deferred_adaln = false);
}
