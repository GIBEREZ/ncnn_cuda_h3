// SPDX-License-Identifier: Apache-2.0
#include "shape_memory.h"
#include "weight_stream.h"

#include <net.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

namespace
{
constexpr int N = 64, K = 128, block = 64;
constexpr uint32_t bf16_tag = 0x01348b83u;

float bias(int j)
{
    return (j % 7 - 3) * 0.125f;
}

bool write_weights(FILE* file, bool with_bias)
{
    uint8_t b[N][K / 2] = {};
    uint16_t c[N];
    float scales[N][2];
    for (int j = 0; j < N; ++j)
    {
        // Two signed INT4 blocks beginning with [0,-7,3] and [0,6,-2].
        b[j][0] = 0x90;
        b[j][1] = 0x03;
        b[j][block / 2] = 0x60;
        b[j][block / 2 + 1] = 0x0e;
        c[j] = ncnn::float32_to_bfloat16(bias(j));
        scales[j][0] = float(1 << (j % 4));
        scales[j][1] = 2.f * scales[j][0];
    }
    // H3 uses an untagged B, optional tagged BF16 C, then untagged FP32 scales.
    const auto write = [&](const auto& v) { return std::fwrite(&v, sizeof(v), 1, file) == 1; };
    return write(b) && (!with_bias || (write(bf16_tag) && write(c))) && write(scales);
}

bool check(const ncnn::Net& net, bool bf16, bool with_bias, bool w4a8)
{
    constexpr float factors[] = {0.f, 1.f, -1.f, 2.f, -2.f, 0.5f, -0.5f, 1.f};
    constexpr int rows = sizeof(factors) / sizeof(float);
    ncnn::Mat input(K, rows, sizeof(uint16_t));
    if (input.empty()) return false;
    std::memset(input.data, 0, input.total() * input.elemsize);
    for (int i = 0; i < rows; ++i)
    {
        for (int g = 0; g < 2; ++g)
        {
            const float f = factors[i] / (g + 1);
            const auto encode = [bf16](float x) {
                return bf16 ? ncnn::float32_to_bfloat16(x) : ncnn::float32_to_float16(x);
            };
            auto p = input.row<uint16_t>(i) + g * block;
            p[0] = encode(127.f * f);
            p[1] = encode(0.5f * f);
            p[2] = encode(-0.5f * f);
        }
    }
    auto ex = net.create_extractor();
    ncnn::Mat output;
    if (ex.input("a", input) || ex.extract("y", output) || output.empty() || output.dims != 2
        || output.w != N || output.h != rows || output.elempack != 1 || output.elemsize != sizeof(uint16_t))
    {
        std::fprintf(stderr, "INT4 extraction failed or returned incorrect shape/precision\n");
        return false;
    }
    for (int i = 0; i < rows; ++i)
        for (int j = 0; j < N; ++j)
        {
            // FP16/BF16 give -5 + 2/2 = -4. Per-block INT8 rounds both half ties
            // away from zero, doubling the dot product. All outputs are exact.
            const float expected = (w4a8 ? -8.f : -4.f) * factors[i] / (1 << (j % 4)) + (with_bias ? bias(j) : 0.f);
            const auto value = output.row<uint16_t>(i)[j];
            const float actual = bf16 ? ncnn::bfloat16_to_float32(value) : ncnn::float16_to_float32(value);
            if (actual != expected)
            {
                std::fprintf(stderr, "INT4 output[%d,%d] = %.9g, expected %.9g\n", i, j, actual, expected);
                return false;
            }
        }
    return true;
}

bool run(const std::string& path, bool with_bias, bool w4a8)
{
    const std::string param = "7767517\n2 2\nInput input 0 1 a\n"
        "Gemm proj 1 1 a y 3=1 5=1 6=1 8=64 9=128 18=401 10=" + std::string(with_bias ? "4\n" : "-1\n");
    std::string error;
    const auto graph = h3::parse_memory_graph(error, param);
    h3::WeightSpans spans;
    if (graph) h3::inspect_weight_storage(error, path, *graph, &spans);
    const auto& weights = spans["proj"];
    if (!error.empty() || weights.size() != (with_bias ? 3u : 2u) || !weights.front().packed_int4
        || weights.front().bytes != N * K / 2 || weights.back().bytes != N * 2 * sizeof(float)
        || (with_bias && weights[1].tag != bf16_tag))
    {
        std::fprintf(stderr, "INT4 weight inventory failed %s\n", error.c_str());
        return false;
    }
    for (bool streamed : {false, true})
        for (bool bf16 : {false, true})
        {
            std::fprintf(stderr, "W4A%d %s %s bias=%d\n", w4a8 ? 8 : 16, streamed ? "streamed" : "resident",
                bf16 ? "BF16" : "FP16", with_bias);
            h3::StageMemory stage;
            if (streamed) stage.streamed = spans;
            h3::ModelReader reader(path, h3::Component::TransformerCore, stage, nullptr);
            ncnn::Net net;
            net.opt.use_cuda = true;
            net.opt.use_packing_layout = false;
            net.opt.use_fp16_storage = !bf16;
            net.opt.use_fp16_arithmetic = net.opt.use_fp16_packed = false;
            net.opt.use_bf16_storage = bf16;
            net.opt.use_int8_inference = true;
            if (!h3::register_streamed_gemm(net, reader) || net.load_param_mem(param.c_str())
                || !net.opt.use_cuda || !net.layers().back()->support_cuda || net.load_model(reader)
                || !reader.complete())
            {
                std::fprintf(stderr, "INT4 CUDA model loading failed\n");
                return false;
            }
            if (!check(net, bf16, with_bias, w4a8)) return false;
        }
    return true;
}
}

int main()
{
    const char* mode = std::getenv("NCNN_CUDA_GEMM_W4A8");
    const bool w4a8 = mode && std::strcmp(mode, "1") == 0;
    for (bool with_bias : {false, true})
    {
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        const auto path = std::string(w4a8 ? "h3-w4a8-" : "h3-w4a16-") + std::to_string(stamp) + ".bin";
        FILE* file = std::fopen(path.c_str(), "wbx");
        if (!file)
        {
            std::perror("create INT4 fixture");
            return 1;
        }
        const bool written = write_weights(file, with_bias);
        const bool passed = std::fclose(file) == 0 && written && run(path, with_bias, w4a8);
        if (std::remove(path.c_str()) != 0 || !passed) return 1;
    }
    return 0;
}
