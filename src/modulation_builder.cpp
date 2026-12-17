// SPDX-License-Identifier: Apache-2.0
#include "modulation_builder.h"
#include "artifact_hash.h"
#include "condition_tables.h"
#include "lora.h"

#include <algorithm>
#include <cmath>
#include <ostream>

namespace h3
{
ncnn::Mat modulation_time_features(const std::vector<float>& times)
{
    ncnn::Mat features(kModulationTimeWidth, (int)times.size());
    if (features.empty())
        return features;
    constexpr int half = kModulationTimeWidth / 2;
    for (int j = 0; j < half; j++)
    {
        const float frequency = std::exp(-std::log(10000.f) * j / half);
        for (int i = 0; i < features.h; i++)
        {
            const float angle = times[i] * frequency;
            features.row(i)[j] = std::cos(angle);
            features.row(i)[half + j] = std::sin(angle);
        }
    }
    return features;
}

namespace
{
// Preserve the portable layout: one checksum, followed by all 51 tables
// for this step. Each projection is [time, width], contiguous across rows.
bool write_step(std::string& error, const std::vector<ncnn::Mat>& values, const std::vector<const char*>& names,
    int first_row, int rows, std::ostream& out)
{
    const int words = rows * (kDiTBlocks * table_width(0) + table_width(kDiTBlocks));
    ncnn::Mat packed(words, (size_t)sizeof(uint16_t));
    if (packed.empty())
    {
        error = "cannot allocate BF16 modulation step";
        return false;
    }
    auto* dst = static_cast<uint16_t*>(packed.data);
    for (int i = 0; i < kModulationTables; ++i)
    {
        const float* p = values[i].row(first_row);
        const int count = rows * values[i].w;
        for (int j = 0; j < count; ++j)
        {
            // run_model returns FP32, including projections previously
            // rounded to BF16. Reject overflow before publishing a bank.
            const uint16_t bits = ncnn::float32_to_bfloat16(p[j]);
            if (!std::isfinite(p[j]) || (bits & 0x7f80u) == 0x7f80u)
            {
                error = std::string("non-finite BF16 modulation value in ") + names[i];
                return false;
            }
            *dst++ = bits;
        }
    }
    const auto bytes = (size_t)words * sizeof(uint16_t);
    const auto hash = hash_bytes(kHashStart, packed.data, bytes);
    out.write(reinterpret_cast<const char*>(&hash), sizeof(hash));
    out.write(static_cast<const char*>(packed.data), bytes);
    if (!out)
    {
        error = "cannot write modulation bank step";
        return false;
    }
    return true;
}
}

bool build_modulations(std::string& error, H3ModelSet& models, bool reference,
    const std::vector<std::vector<float>>& schedule, const std::vector<ncnn::Mat>& features,
    const std::vector<const char*>& names, std::ostream& out, bool batch_steps)
{
    if (features.size() != schedule.size() || names.size() != kModulationTables)
    {
        error = "inconsistent modulation schedule or output names";
        return false;
    }
    const auto* lora = models.lora();
    const bool pi = lora && lora->pi_steps() != 0;
    const auto* producer
        = pi ? nullptr : models.prepare(error, reference ? Component::ReferenceModulations : Component::Modulations);
    if (!pi && !producer)
        return false;

    // Gemm with constant weights, Swish and Packing are independent per
    // timestep. Limit a batch to 8 rows (~74 MiB for all BF16 projections).
    // Keep pi-H3 and explicit portable bakes on the original step boundaries.
    constexpr int max_rows = 8;
    for (size_t first = 0; first < features.size();)
    {
        size_t end = first + 1;
        int rows = features[first].h;
        while (batch_steps && !pi && end < features.size() && rows + features[end].h <= max_rows)
            rows += features[end++].h;

        ncnn::Mat input = features[first];
        if (end > first + 1)
        {
            input.create(kModulationTimeWidth, rows);
            if (input.empty())
            {
                error = "cannot allocate batched modulation features";
                return false;
            }
            float* dest = input.row(0);
            for (size_t step = first; step < end; ++step)
                dest = std::copy_n(features[step].row(0), features[step].h * kModulationTimeWidth, dest);
        }
        std::vector<ncnn::Mat> values;
        if (pi ? !lora->make_modulations(error, schedule[first], values)
               : !run_model(error, *producer, { { "time_features", input, true } }, names, values))
            return false;
        if (values.size() != kModulationTables)
        {
            error = "incomplete modulation producer outputs";
            return false;
        }
        for (int i = 0; i < kModulationTables; ++i)
        {
            const auto& value = values[i];
            if (value.empty() || value.dims != 2 || value.elempack != 1 || value.elemsize != sizeof(float)
                || value.w != table_width(i) || value.h != rows)
            {
                error = std::string("unexpected modulation output shape or data type: ") + names[i];
                return false;
            }
        }
        int offset = 0;
        for (size_t step = first; step < end; ++step)
        {
            if (!write_step(error, values, names, offset, features[step].h, out))
                return false;
            offset += features[step].h;
        }
        first = end;
    }
    return true;
}
}
