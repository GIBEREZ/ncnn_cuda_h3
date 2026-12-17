// SPDX-License-Identifier: Apache-2.0
// Build this offline tool against Tencent/ncnn, separately from the CUDA app.
// H3 has >100 GiB of transformer weights. Keep just one Gemm in memory.
#include "shape_memory.h"
#include "datareader.h"
#include "modelbin.h"
#include "ncnndit_quant.h"

#include <chrono>
#include <filesystem>
#include <stdexcept>

namespace fs = std::filesystem;
using File = std::unique_ptr<FILE, decltype(&fclose)>;

static void check(bool ok, const std::string& msg)
{
    if (!ok) throw std::runtime_error(msg);
}

static void write_bytes(FILE* out, const void* data, size_t n)
{
    check(fwrite(data, 1, n, out) == n, "weight write failed");
}

static void copy_to(FILE* in, FILE* out, uint64_t end)
{
    auto pos = _ftelli64(in);
    check(pos >= 0 && uint64_t(pos) <= end, "invalid source offset");
    static std::vector<unsigned char> buf(1024 * 1024);
    for (uint64_t remaining = end - pos; remaining;)
    {
        const size_t n = std::min<uint64_t>(remaining, buf.size());
        check(fread(buf.data(), 1, n, in) == n, "weight read failed");
        write_bytes(out, buf.data(), n);
        remaining -= n;
    }
}

static void convert(const std::string& src, const std::string& dst, int threads)
{
    const auto start = std::chrono::steady_clock::now();
    const auto elapsed = [&]() { return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count(); };
    const auto bin = dst + ".bin", param = dst + ".param";
    check(!fs::exists(bin) && !fs::exists(param), "target exists: " + dst);
    std::string error;
    auto graph = h3::read_memory_graph(error, src + ".param");
    check(graph && error.empty(), error);
    h3::WeightSpans spans;
    h3::inspect_weight_storage(error, src + ".bin", *graph, &spans);
    check(error.empty(), error);
    DiTQuantizeParams recipe;
    recipe.bits = 4;
    recipe.block_size = 64;
    recipe.act = 0;
    const int term = llm_weight_block_quantize_term(recipe.bits, recipe.block_size);
    check(term == 401 && is_valid_dit_quantize_params(recipe), "unsupported ncnn version");
    File in(fopen((src + ".bin").c_str(), "rb"), fclose);
    File out(fopen((bin + ".part").c_str(), "wbx"), fclose);
    check(in && out, "cannot open weights, check destination directory and .part files");
    ncnn::DataReaderFromStdio reader(in.get());
    ncnn::ModelBinFromDataReader mb(reader);
    std::set<std::string> selected;
    uint64_t elements = 0;
    for (const auto& node : graph->nodes)
    {
        if (node.type != "Gemm") continue;
        const auto get = [&](int id) {
            const int64_t v = node.integer(error, id);
            check(error.empty() && v >= INT_MIN && v <= INT_MAX, "invalid Gemm parameter at " + node.name);
            return static_cast<int>(v);
        };
        check(!get(18), "already quantized at " + node.name);
        // Keep dynamic projections and explicit FP32 boundaries as exported.
        if (!get(5) || get(31) == 4) continue;
        check(get(3) == 1 && !get(4) && !get(23) && get(8) > 0 && get(9) > 0 && get(8) <= INT_MAX / get(9),
              "unsupported H3 Gemm layout at " + node.name);
        const auto& weights = spans.at(node.name);
        const auto& b = weights.at(0);
        check(b.tag == 0x01348B83u && b.offset >= 4, "expected tagged BF16 at " + node.name);
        copy_to(in.get(), out.get(), b.offset - 4);
        const auto target_offset = _ftelli64(out.get());
        ncnn::ParamDict pd;
        for (int id : {2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14}) pd.set(id, get(id));
        ncnn::Gemm op;
        check(op.load_param(pd) == 0, "invalid Gemm " + node.name);
        op.B_data = static_cast<const ncnn::ModelBin&>(mb).load(op.constantK, op.constantN, 0);
        check(!op.B_data.empty() && _ftelli64(in.get()) == b.offset + b.bytes && is_supported_dit_gemm(&op, 0, 0),
              "cannot read Gemm B at " + node.name);
        ncnn::Mat packed, scales;
        check(quantize_dit_weight(&op, recipe, scales, &packed, threads) == 0, "quantization failed at " + node.name);
        // Mat::total() includes the allocator's 16-byte tail padding. ncnn
        // files store logical rows and align only the whole B to four bytes.
        const size_t bytes = size_t(packed.w) * packed.h * packed.elemsize;
        write_bytes(out.get(), packed.data, bytes);
        const uint32_t zero = 0;
        write_bytes(out.get(), &zero, (4 - bytes % 4) % 4);
        // ncnn stores tagged C between raw packed B and the FP32 block scales.
        const auto& last = weights.back();
        copy_to(in.get(), out.get(), last.offset + last.bytes);
        const float* s = scales;
        const size_t scale_count = size_t(scales.w) * scales.h;
        for (size_t i = 0; i < scale_count; ++i)
            check(std::isfinite(s[i]) && s[i] > 0.f, "invalid scale at " + node.name);
        write_bytes(out.get(), scales.data, scale_count * scales.elemsize);
        check(selected.insert(node.name).second, "duplicate Gemm " + node.name);
        elements += b.elements;
        printf("%s %zu %s src=%llu:%llu dst=%lld:%lld %.2fs\n", src.c_str(), selected.size(), node.name.c_str(),
               (unsigned long long)b.offset - 4, (unsigned long long)(last.offset + last.bytes),
               target_offset, _ftelli64(out.get()), elapsed());
        fflush(stdout);
    }
    check(!selected.empty(), "no eligible Gemm weights");
    copy_to(in.get(), out.get(), fs::file_size(src + ".bin"));
    check(fclose(out.release()) == 0, "cannot finalize weights");
    std::ifstream original(src + ".param");
    std::ofstream converted(param + ".part", std::ios::binary);
    std::string line;
    while (std::getline(original, line))
    {
        std::istringstream row(line);
        std::string type, name;
        row >> type >> name;
        if (type == "Gemm" && selected.count(name)) line += " 18=" + std::to_string(term);
        converted << line << '\n';
    }
    converted.close();
    check(original.eof() && converted.good(), "cannot write graph");
    fs::rename(bin + ".part", bin);
    fs::rename(param + ".part", param);
    printf("Converted %s layers=%zu weights=%llu bytes=%llu elapsed=%.2fs\n", dst.c_str(), selected.size(),
           (unsigned long long)elements, (unsigned long long)fs::file_size(bin), elapsed());
}

int main(int argc, char** argv)
{
    try
    {
        check(argc == 4, "usage: quantize_h3 <input.ncnn> <output.ncnn> <threads>");
        const int threads = std::stoi(argv[3]);
        check(threads > 0 && threads <= 128, "invalid thread count");
        convert(argv[1], argv[2], threads);
        return 0;
    }
    catch (const std::exception& e)
    {
        fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
