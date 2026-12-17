// SPDX-License-Identifier: Apache-2.0
#include "weight_stream.h"
#include "shape_memory.h"

#include <net.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>

namespace
{
constexpr int N = 64, K = 128;
constexpr float weight_scale = 32.f;
constexpr uint32_t int8_tag = 0x000D4B38u;

int weight(int j, int k)
{
    return (37 * j + 17 * k + 3 * j * k) % 255 - 127;
}

float bias(int j)
{
    return (j % 11 - 5) * 0.125f;
}

bool write_weights(FILE* file, bool with_bias)
{
    int8_t b[N * K];
    float c[N];
    for (int j = 0; j < N; ++j)
    {
        for (int k = 0; k < K; ++k)
            b[j * K + k] = static_cast<int8_t>(weight(j, k));
        c[j] = bias(j);
    }
    const auto write = [&](const auto& value) { return std::fwrite(&value, sizeof(value), 1, file) == 1; };
    return write(int8_tag) && write(b) && (!with_bias || (write(uint32_t{0}) && write(c))) && write(weight_scale);
}

bool check(const ncnn::Net& net, int rows, bool bf16, bool with_bias)
{
    ncnn::Mat input(K, rows, sizeof(uint16_t));
    if (input.empty())
        return false;
    // Exact binary fractions in both formats, including an all-zero row and signed rounding ties.
    for (int i = 0; i < rows; ++i)
        for (int k = 0; k < K; ++k)
        {
            const float a = i == 0 ? 0.f : ((i * 7 + k * 11) % 65 - 32) * (1 << (i % 4)) / 32.f;
            input.row<uint16_t>(i)[k] = bf16 ? ncnn::float32_to_bfloat16(a) : ncnn::float32_to_float16(a);
        }
    auto ex = net.create_extractor();
    ncnn::Mat output;
    if (ex.input("a", input) || ex.extract("y", output) || output.empty() || output.dims != 2
        || output.w != N || output.h != rows || output.elempack != 1 || output.elemsize != sizeof(uint16_t))
    {
        std::fprintf(stderr, "W8A8 extraction failed or returned incorrect output shape/precision\n");
        return false;
    }
    const auto decode = [bf16](uint16_t x) {
        return bf16 ? ncnn::bfloat16_to_float32(x) : ncnn::float16_to_float32(x);
    };
    for (int i = 0; i < rows; ++i)
    {
        const auto a = [&](int k) { return decode(input.row<uint16_t>(i)[k]); };
        float peak = 0.f;
        for (int k = 0; k < K; ++k)
            peak = std::max(peak, std::abs(a(k)));
        const float scale = peak == 0.f ? 1.f : 127.f / peak;
        for (int j = 0; j < N; ++j)
        {
            int sum = 0;
            for (int k = 0; k < K; ++k)
                sum += static_cast<int>(std::round(a(k) * scale)) * weight(j, k);
            const float expected = sum * (1.f / (scale * weight_scale)) + (with_bias ? bias(j) : 0.f);
            const float actual = decode(output.row<uint16_t>(i)[j]);
            const float tolerance = 1e-6f + std::abs(expected) * (bf16 ? 0.004f : 0.0005f);
            if (!std::isfinite(actual) || std::abs(actual - expected) > tolerance)
            {
                std::fprintf(stderr, "W8A8 output[%d,%d] = %.9g, expected %.9g\n", i, j, actual, expected);
                return false;
            }
        }
    }
    return true;
}

bool run(const std::string& path, bool with_bias)
{
    const std::string param = "7767517\n2 2\nInput input 0 1 a\n"
        "Gemm proj 1 1 a y 3=1 5=1 6=1 8=64 9=128 18=2 10=" + std::string(with_bias ? "4\n" : "-1\n");
    std::string error;
    const auto graph = h3::parse_memory_graph(error, param);
    h3::WeightSpans spans;
    if (graph)
        h3::inspect_weight_storage(error, path, *graph, &spans);
    if (!error.empty() || spans["proj"].size() != (with_bias ? 3u : 2u))
    {
        std::fprintf(stderr, "W8A8 weight inventory failed %s\n", error.c_str());
        return false;
    }
    for (bool streamed : {false, true})
        for (bool bf16 : {false, true})
        {
            std::fprintf(stderr, "W8A8 %s %s bias=%d\n", streamed ? "streamed" : "resident",
                bf16 ? "BF16" : "FP16", with_bias);
            h3::StageMemory stage;
            if (streamed)
                stage.streamed = spans;
            h3::ModelReader reader(path, h3::Component::Text, stage, nullptr);
            ncnn::Net net;
            net.opt.use_cuda = true;
            net.opt.use_packing_layout = false;
            net.opt.use_fp16_storage = !bf16;
            net.opt.use_fp16_arithmetic = false;
            net.opt.use_bf16_storage = bf16;
            net.opt.use_int8_inference = true;
            net.opt.use_int8_storage = true;
            net.opt.use_int8_arithmetic = true;
            if (!h3::register_streamed_gemm(net, reader) || net.load_param_mem(param.c_str())
                || !net.opt.use_cuda || !net.layers().back()->support_cuda || net.load_model(reader)
                || !reader.complete())
            {
                std::fprintf(stderr, "W8A8 CUDA model loading failed\n");
                return false;
            }
            // Reuse one reader and model for the small fused kernel and the aligned cuBLAS path.
            if (!check(net, 5, bf16, with_bias) || !check(net, 64, bf16, with_bias))
                return false;
        }
    return true;
}
}

int main()
{
    for (bool with_bias : {false, true})
    {
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        const std::string path = "h3-w8a8-" + std::to_string(stamp) + ".bin";
        FILE* file = std::fopen(path.c_str(), "wbx");
        if (!file)
        {
            std::perror("create W8A8 fixture");
            return 1;
        }
        const bool written = write_weights(file, with_bias);
        const bool passed = std::fclose(file) == 0 && written && run(path, with_bias);
        if (std::remove(path.c_str()) != 0 || !passed)
            return 1;
    }
    return 0;
}
