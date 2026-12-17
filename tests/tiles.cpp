// SPDX-License-Identifier: Apache-2.0
#include <cuda_runtime_api.h>
#include "tile_compute.h"
#include "weight_stream.h"

#include <command.h>
#include <net.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace
{
void configure(ncnn::Net& net, bool bf16)
{
    auto& opt = net.opt;
    opt.use_cuda = true;
    opt.use_packing_layout = false;
    opt.use_fp16_packed = opt.use_fp16_arithmetic = opt.use_fp16_storage = false;
    opt.use_bf16_storage = bf16;
    opt.use_int8_inference = true;
    opt.blob_cudaallocator = opt.workspace_cudaallocator = ncnn::CudaAllocator::get_device_pool(0);
}

// Use the unmodified CUDA extractor as the full-sequence reference. Sparse
// weights and dyadic inputs keep both GEMMs exact across CUDA dispatch paths.
bool compare(const ncnn::Net& net, const std::vector<ncnn::Mat>& inputs, int tile_rows,
    const h3::ModelReader* reader = nullptr, size_t expected_loads = 0)
{
    const size_t begin = inputs.size();
    const auto& layers = net.layers();
    const auto& bottoms = layers[begin]->bottoms;
    const auto& tops = layers.back()->tops;
    auto ex = net.create_extractor();
    std::vector<ncnn::CudaMat> gpu_inputs;
    if (bottoms.size() != inputs.size()) return false;
    for (size_t i = 0; i < inputs.size(); ++i)
    {
        if (ex.input(bottoms[i], inputs[i])) return false;
        gpu_inputs.emplace_back(inputs[i], net.opt.blob_cudaallocator);
        if (gpu_inputs.back().empty()) return false;
    }
    std::vector<ncnn::Mat> reference(tops.size());
    for (size_t i = 0; i < tops.size(); ++i)
        if (ex.extract(tops[i], reference[i]) || reference[i].empty()) return false;

    const size_t before = reader ? reader->stream_loads() : 0;
    std::string error;
    std::vector<ncnn::CudaMat> outputs(tops.size());
    if (!h3::run_cuda_tiles(error, layers, begin, layers.size() - begin, gpu_inputs, outputs, tile_rows, net.opt)
        || outputs.size() != tops.size())
    {
        std::fprintf(stderr, "tile execution failed (%d rows per tile) %s\n", tile_rows, error.c_str());
        return false;
    }
    if (reader && reader->stream_loads() - before != expected_loads)
    {
        std::fprintf(stderr, "expected %zu streamed loads, got %zu\n", expected_loads, reader->stream_loads() - before);
        return false;
    }
    ncnn::CudaCompute cuda(0);
    for (size_t i = 0; i < outputs.size(); ++i)
    {
        const auto& ref = reference[i];
        ncnn::Mat actual;
        if (cuda.Download_Device(outputs[i], actual) || actual.dims != 2 || actual.h != inputs[0].h
            || actual.h != ref.h || actual.w != ref.w || actual.elemsize != ref.elemsize
            || actual.elemsize != inputs[0].elemsize)
            return false;
        bool nonzero = false;
        for (int r = 0; r < actual.h; ++r)
            for (int c = 0; c < actual.w; ++c)
            {
                const auto value = [r, c](const ncnn::Mat& m) {
                    return m.elemsize == 2 ? ncnn::bfloat16_to_float32(m.row<uint16_t>(r)[c]) : m.row(r)[c];
                };
                const float want = value(ref), got = value(actual);
                if (!std::isfinite(got) || got != want)
                {
                    std::fprintf(stderr, "tile=%d output[%zu][%d,%d] got %.9g expected %.9g\n",
                        tile_rows, i, r, c, got, want);
                    return false;
                }
                nonzero |= got != 0.f;
            }
        if (!nonzero) return false;
    }
    return true;
}

bool adaln(bool bf16)
{
    const char param[] =
        "7767517\n5 10\n"
        "Input input 0 1 selector\nInput table 0 1 table\nInput bias 0 1 bias\n"
        "Gemm adaln_00_expanded 3 1 selector table bias expanded 2=0 3=0\n"
        "Slice adaln_00_params 1 6 expanded sa ba ga sf bf gf -23300=6,32,32,32,32,32,32 1=1\n";
    ncnn::Net net;
    configure(net, bf16);
    if (net.load_param_mem(param) || !net.opt.use_cuda || net.load_model(ncnn::DataReader())) return false;
    ncnn::Mat table(192, 3), bias(192, 1);
    for (int c = 0; c < 192; ++c)
    {
        bias.row(0)[c] = (c % 5 - 2) * 0.125f;
        for (int j = 0; j < 3; ++j)
            table.row(j)[c] = (c + 17 * j - 96) * 0.0625f;
    }
    for (const int rows : { 17, 2048, 2049 })
    {
        ncnn::Mat selector(3, rows);
        selector.fill(0.f);
        for (int r = 0; r < rows; ++r) selector.row(r)[r % 3] = 1.f;
        std::vector<ncnn::Mat> inputs { selector, table, bias };
        if (bf16)
            for (auto& input : inputs)
            {
                ncnn::Mat narrow;
                ncnn::cast_float32_to_bfloat16(input, narrow);
                input = narrow;
            }
        if (!compare(net, inputs, 1024)) return false;
    }
    return true;
}

bool write_projection(FILE* file, int n, int k, bool packed)
{
    const auto write = [file](auto v) { return std::fwrite(&v, sizeof(v), 1, file) == 1; };
    if (!packed && !write(0x01348b83u)) return false;
    for (int j = 0; j < n; ++j)
    {
        const int column = (j * 11 + j / 17) % k;
        if (packed)
        {
            std::vector<uint8_t> row(k / 2);
            row[column / 2] = uint8_t((j % 2 ? 0xf : 1) << (4 * (column % 2)));
            if (std::fwrite(row.data(), 1, row.size(), file) != row.size()) return false;
        }
        else
            for (int c = 0; c < k; ++c)
                if (!write(ncnn::float32_to_bfloat16(c == column ? (j % 2 ? -1.f : 1.f) : 0.f))) return false;
    }
    if (packed)
        for (int i = 0; i < n * (k / 64); ++i)
            if (!write(1.f)) return false;
    return true;
}

bool ffn(const std::string& path, bool packed)
{
    const std::string term = packed ? " 18=401\n" : "\n";
    const std::string param =
        "7767517\n6 7\nInput input 0 1 x\n"
        "Gemm up 1 1 x z 3=1 5=1 6=1 8=256 9=64 10=-1" + term +
        "Slice split 1 2 z a b -23300=2,-233,-233 1=1\n"
        "Swish swish 1 1 b g\n"
        "BinaryOp mul 2 1 a g h 0=2\n"
        "Gemm down 1 1 h y 3=1 5=1 6=1 8=64 9=128 10=-1" + term;
    std::string error;
    const auto graph = h3::parse_memory_graph(error, param);
    h3::WeightSpans spans;
    if (graph) h3::inspect_weight_storage(error, path, *graph, &spans);
    if (!error.empty() || !spans.count("up") || !spans.count("down")) return false;
    for (int mask = 0; mask < 4; ++mask)
    {
        h3::StageMemory stage;
        for (int i = 0; i < 2; ++i)
        {
            const char* name = i ? "down" : "up";
            if (mask & (1 << i)) stage.streamed[name] = spans.at(name);
            else if (!packed) stage.native_bf16.insert(name);
        }
        h3::ModelReader reader(path, h3::Component::TransformerCore, stage, nullptr);
        ncnn::Net net;
        configure(net, true);
        if (!h3::register_streamed_gemm(net, reader) || net.load_param_mem(param.c_str())
            || !net.opt.use_cuda || net.load_model(reader) || !reader.complete()) return false;
        // Single, whole and partial tiles. Include the 526-token H3 smoke shape.
        for (int rows : { 9, 32, 35, 526 })
        {
            ncnn::Mat x(64, rows, sizeof(uint16_t));
            for (int r = 0; r < rows; ++r)
                for (int c = 0; c < 64; ++c)
                    x.row<uint16_t>(r)[c] = ncnn::float32_to_bfloat16(((r * 13 + c * 3) % 47 - 23) * 0.0625f);
            if (!compare(net, { x }, rows == 526 ? 128 : 16, &reader, stage.streamed.size()))
            {
                std::fprintf(stderr, "FFN failed INT4=%d streamed=%d rows=%d\n", packed, mask, rows);
                return false;
            }
        }
    }
    return true;
}
}

int main()
{
    const char* mode = std::getenv("NCNN_CUDA_GEMM_W4A8");
    const bool w4a8 = mode && std::strcmp(mode, "1") == 0;
    if (!adaln(false) || !adaln(true))
    {
        std::fprintf(stderr, "AdaLN tiling failed\n");
        return 1;
    }
    for (bool packed : { false, true })
    {
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        const std::string path = (w4a8 ? "h3-tiles-w4a8-" : "h3-tiles-w4a16-") + std::to_string(stamp) + ".bin";
        FILE* file = std::fopen(path.c_str(), "wbx");
        if (!file) return 1;
        const bool written = write_projection(file, 256, 64, packed) && write_projection(file, 64, 128, packed);
        const bool passed = std::fclose(file) == 0 && written && ffn(path, packed);
        if (std::remove(path.c_str()) != 0 || !passed) return 1;
    }
    return 0;
}
