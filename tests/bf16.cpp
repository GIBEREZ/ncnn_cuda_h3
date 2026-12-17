// SPDX-License-Identifier: Apache-2.0
#include "models.h"
#include "weight_stream.h"
#include <net.h>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>

namespace
{
const char graph[] =
    "7767517\n"
    "3 3\n"
    "Input input 0 1 a\n"
    "Gemm first 1 1 a hidden 3=1 5=1 6=1 8=32 9=32 10=4\n"
    "Gemm second 1 1 hidden out 3=1 5=1 6=1 8=32 9=32 10=4\n";

bool test_mask(const std::string& path)
{
    const char param[] =
        "7767517\n2 2\nInput input 0 1 a\n"
        "Gemm proj 1 1 a out 3=1 5=1 6=1 8=32 9=32 10=-1 31=4\n";
    constexpr float factor = 1.f + 1.f / 1024; // BF16 would round this to 1.
    {
        std::ofstream out(path, std::ios::binary);
        const uint32_t tag = 0;
        out.write(reinterpret_cast<const char*>(&tag), sizeof(tag));
        for (int i = 0; i < 32 * 32; ++i)
        {
            const float v = i % 33 ? 0.f : factor;
            out.write(reinterpret_cast<const char*>(&v), sizeof(v));
        }
        if (!out) return false;
    }
    std::string error;
    auto parsed = h3::parse_memory_graph(error, param);
    if (!parsed) return false;
    h3::StageMemory stage;
    h3::inspect_weight_storage(error, path, *parsed, &stage.streamed);
    if (!error.empty()) return false;
    h3::ModelReader reader(path, h3::Component::TransformerCore, stage, nullptr);
    ncnn::Net net;
    net.opt.use_cuda = true;
    net.opt.use_bf16_storage = true;
    net.opt.use_fp16_arithmetic = net.opt.use_fp16_storage = net.opt.use_fp16_packed = false;
    net.opt.use_packing_layout = false;
    if (!h3::register_streamed_gemm(net, reader) || net.load_param_mem(param) || !net.opt.use_cuda
        || net.load_model(reader) || !reader.complete()) return false;
    ncnn::Mat input(32, 3);
    input.fill(1.f);
    std::vector<ncnn::Mat> values;
    if (!h3::run_model(error, net, {{"a", input, true}}, {"out"}, values)) return false;
    for (int i = 0; i < input.w * input.h; ++i)
        if (values[0][i] != factor) return false;
    return true;
}

bool test(const std::string& path)
{
    {
        std::ofstream out(path, std::ios::binary);
        const auto write = [&](auto v) { out.write(reinterpret_cast<const char*>(&v), sizeof(v)); };
        for (int i = 0; i < 2; ++i)
        {
            write(0x01348b83u);
            for (int j = 0; j < 32 * 32; ++j)
                write(ncnn::float32_to_bfloat16(j % 33 ? 0.f : 2.f));
            write(0u);
            for (int j = 0; j < 32; ++j) write(0.25f);
        }
        if (!out) return false;
    }
    std::string error;
    auto parsed = h3::parse_memory_graph(error, graph);
    if (!parsed) return false;
    h3::WeightSpans spans;
    h3::inspect_weight_storage(error, path, *parsed, &spans);
    if (!error.empty()) return false;

    ncnn::Mat input(32, 9);
    for (int i = 0; i < 32 * 9; ++i) input[i] = (i % 13 - 6) * 0.125f;
    // Check both orderings. The skipped matrix must advance the sequential
    // reader over its bias and the other matrix must consume the next tag.
    for (int mask = 0; mask < 4; ++mask)
    {
        h3::StageMemory stage;
        for (int i = 0; i < 2; ++i)
        {
            const auto name = i ? "second" : "first";
            if (mask & (1 << i)) stage.streamed[name] = spans.at(name);
            else stage.native_bf16.insert(name);
        }
        h3::ModelReader reader(path, h3::Component::Text, stage, nullptr);
        ncnn::Net net;
        net.opt.use_cuda = true;
        net.opt.use_bf16_storage = true;
        net.opt.use_fp16_arithmetic = net.opt.use_fp16_storage = net.opt.use_fp16_packed = false;
        net.opt.use_packing_layout = false;
        if (!h3::register_streamed_gemm(net, reader) || net.load_param_mem(graph) || !net.opt.use_cuda
            || net.load_model(reader) || !reader.complete()) return false;
        std::vector<ncnn::Mat> values;
        if (!h3::run_model(error, net, {{"a", input}}, {"out"}, values))
        {
            std::fprintf(stderr, "%s\n", error.c_str());
            return false;
        }
        if (values[0].w != input.w || values[0].h != input.h) return false;
        for (int i = 0; i < 32 * 9; ++i)
            if (values[0][i] != 4.f * input[i] + 0.75f) return false;
    }
    return true;
}
}

int main()
{
    const auto id = std::chrono::steady_clock::now().time_since_epoch().count();
    const auto path = "h3-bf16-" + std::to_string(id) + ".bin";
    const bool ok = test(path) && test_mask(path);
    std::remove(path.c_str());
    if (!ok) std::fprintf(stderr, "BF16 CUDA projection check failed\n");
    return ok ? 0 : 1;
}
