// SPDX-License-Identifier: Apache-2.0
#include "shape_memory.h"
#include "filesystem_utils.h"
#include <algorithm>
#include <climits>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <limits>
#include <set>
#include <sstream>
#include <utility>
namespace h3
{
namespace
{
uint64_t add(std::string& error, uint64_t a, uint64_t b)
{
    if (a > std::numeric_limits<uint64_t>::max() - b)
    {
        error = "memory shape addition overflow";
        return {};
    }
    return a + b;
}
uint64_t multiply(std::string& error, uint64_t a, uint64_t b)
{
    if (b && a > std::numeric_limits<uint64_t>::max() / b)
    {
        error = "memory shape multiplication overflow";
        return {};
    }
    return a * b;
}
uint64_t aligned_memory_bytes(std::string& error, uint64_t value, uint64_t alignment)
{
    if (!alignment)
    {
        error = "zero allocation alignment";
        return {};
    }
    return multiply(error, add(error, value, alignment - 1) / alignment, alignment);
}
}
int64_t MemoryNode::integer(std::string& error, int key, int64_t fallback) const
{
    auto value = parameters.find(key);
    return value == parameters.end() ? fallback : parse_i64(error, value->second);
}
std::shared_ptr<const MemoryGraph> parse_memory_graph(std::string& error, const std::string& text)
{
    auto graph = std::make_shared<MemoryGraph>();
    std::istringstream file(text);
    std::string line;
    std::getline(file, line);
    if (line != "7767517" && line != "7767517\r")
    {
        error = "unsupported model graph magic for resource planning";
        return {};
    }
    std::getline(file, line);
    while (std::getline(file, line))
    {
        std::istringstream row(line);
        MemoryNode node;
        int inputs = 0, outputs = 0;
        if (!(row >> node.type >> node.name >> inputs >> outputs))
            continue;
        if (inputs < 0 || outputs < 1)
        {
            error = "invalid resource graph node";
            return {};
        }
        node.inputs.resize(static_cast<size_t>(inputs));
        node.outputs.resize(static_cast<size_t>(outputs));
        for (auto& value : node.inputs)
            row >> value;
        for (auto& value : node.outputs)
            row >> value;
        std::string field;
        while (row >> field)
        {
            const auto equal = field.find('=');
            if (equal == std::string::npos)
            {
                error = "invalid resource graph parameter";
                return {};
            }
            const int id = parse_i32(error, field.substr(0, equal));
            if (!error.empty())
                return {};
            std::string value = field.substr(equal + 1);
            if (value.size() >= 2 && value.front() == '"' && value.back() == '"')
            {
                node.quoted_parameters.insert(id);
                value = value.substr(1, value.size() - 2);
            }
            node.parameters[id] = std::move(value);
        }
        for (const auto& value : node.outputs)
            if (!graph->producers.emplace(value, graph->nodes.size()).second)
            {
                error = "duplicate resource graph output: " + value;
                return {};
            }
        graph->nodes.push_back(std::move(node));
    }
    return graph;
}
std::shared_ptr<const MemoryGraph> read_memory_graph(std::string& error, const std::string& path)
{
    std::ifstream file(path);
    if (!file)
    {
        error = "cannot read resource graph: " + path;
        return {};
    }
    std::ostringstream contents;
    contents << file.rdbuf();
    return parse_memory_graph(error, contents.str());
}

void inspect_weight_storage(std::string& error, const std::string& path, const MemoryGraph& graph, WeightSpans* spans)
{
    std::ifstream file(path, std::ios::binary);
    if (!file)
    {
        error = "cannot read model weight storage metadata: " + path;
        return;
    }
    const uint64_t total = fsutil::file_size(error, path);
    if (!error.empty())
        return;

    uint64_t offset = 0;
    for (const auto& node : graph.nodes)
    {
        const auto record = [&](uint64_t elements, uint64_t payload, uint32_t tag, bool packed_int4 = false)
        {
            if (!error.empty()) return;
            if (offset > total || payload > total - offset)
            {
                error = "model tensor storage exceeds the weight file: " + node.name;
                return;
            }
            if (spans)
                (*spans)[node.name].push_back({ offset, elements, payload, tag, packed_int4 });
            offset += payload;
        };
        const auto consume = [&](uint64_t elements, bool tagged, bool int8_matrix = false) -> void
        {
            uint64_t payload = multiply(error, elements, 4);
            if (!error.empty())
                return;

            uint32_t tag = 0;
            if (tagged)
            {
                unsigned char bytes[4];
                if (offset > total || total - offset < 4)
                {
                    error = "truncated model weight storage header: " + node.name;
                    return;
                }
                file.seekg(static_cast<std::streamoff>(offset));
                file.read(reinterpret_cast<char*>(bytes), 4);
                if (!file)
                {
                    error = "cannot read model weight storage header: " + node.name;
                    return;
                }
                offset += 4;
                tag = static_cast<uint32_t>(bytes[0]) | (static_cast<uint32_t>(bytes[1]) << 8)
                    | (static_cast<uint32_t>(bytes[2]) << 16) | (static_cast<uint32_t>(bytes[3]) << 24);
                if (int8_matrix != (tag == 0x000D4B38u))
                {
                    error = "Gemm INT8 tag and quantization mode disagree at " + node.name;
                    return;
                }
                if (tag == 0x01306B47u || tag == 0x01348B83u)
                {
                    payload = aligned_memory_bytes(error, multiply(error, elements, 2), 4);
                }
                else if (int8_matrix)
                {
                    payload = aligned_memory_bytes(error, elements, 4);
                }
                else if (tag != 0 && tag != 0x0002C056u)
                {
                    error = "unsupported H3 weight storage tag at " + node.name;
                    return;
                }
            }
            record(elements, payload, tag);
        };
        const auto get
            = [&](int key, int64_t fallback = 0) { return static_cast<uint64_t>(node.integer(error, key, fallback)); };
        if (node.type == "Gemm")
        {
            const auto mode = get(18);
            const bool packed_int4 = (mode >= 400 && mode <= 402) || (mode >= 410 && mode <= 412);
            if (mode != 0 && ((!packed_int4 && mode != 2) || get(4) || get(5) != 1))
            {
                error = "unsupported CUDA Gemm quantization at " + node.name
                    + " (expected floating point or constant B with 18=2, 400-402 or 410-412)";
                return;
            }
            if (get(4))
            {
                consume(multiply(error, get(7), get(9)), true);
                if (!error.empty())
                    return;
            }

            uint64_t scale_count = 0;
            if (packed_int4)
            {
                const auto n = get(8), k = get(9);
                if (get(3) != 1 || get(2) > 1 || get(6) > 1 || get(11) > 1 || get(12) > 1
                    || get(13) > 1 || get(14) > 1 || get(23) || !k || k > INT_MAX || !n || n > INT_MAX / ((k + 1) / 2))
                {
                    error = "invalid CUDA INT4 Gemm layout or matrix dimensions at " + node.name;
                    return;
                }
                // ncnn starts each transposed row at a byte boundary. Only the
                // complete untagged matrix receives four-byte padding.
                const auto block = 32u << (mode % 10);
                scale_count = n * ((k + block - 1) / block);
                record(n * k, aligned_memory_bytes(error, n * ((k + 1) / 2), 4), 0, true);
                if (!error.empty()) return;
            }
            else if (get(5))
            {
                consume(multiply(error, get(8), get(9)), true, mode == 2);
                if (!error.empty())
                    return;
            }

            const auto broadcast = get(6) ? node.integer(error, 10) : -1;
            if (broadcast != -1)
            {
                uint64_t elements = 0;
                if (broadcast == 0) elements = 1;
                else if (broadcast == 1 || broadcast == 2) elements = get(7);
                else if (broadcast == 3) elements = multiply(error, get(7), get(8));
                else if (broadcast == 4) elements = get(8);
                if (!elements || elements > INT_MAX)
                {
                    error = "invalid CUDA Gemm bias layout at " + node.name;
                    return;
                }
                consume(elements, true);
                if (!error.empty())
                    return;
            }
            if (mode == 2)
                consume(1, false);
            if (packed_int4)
            {
                // FP32 block divisors and optional input multipliers follow C.
                // Gemm_cuda validates their values at load time.
                consume(scale_count, false);
                if (!error.empty()) return;
                if (mode >= 410) consume(get(9), false);
            }
        }
        else if (node.type == "Convolution" || node.type == "Convolution3D" || node.type == "ConvolutionDepthWise"
            || node.type == "Deconvolution" || node.type == "DeconvolutionDepthWise")
        {
            consume(get(6), true);

            if (get(5))
            {
                consume(get(0), false);
            }
        }
        else if (node.type == "RMSNorm" && get(2, 1))
        {
            consume(get(0), false);
        }
        else if (node.type == "LayerNorm" && get(2, 1))
        {
            consume(get(0), false);

            consume(get(0), false);
        }
        else if (node.type == "GroupNorm" && get(3, 1))
        {
            consume(get(1), false);

            consume(get(1), false);
        }
        else if (node.type == "Snake")
        {
            consume(multiply(error, get(0), 2), false);
        }
        else if (node.type == "MemoryData")
        {
            uint64_t elements = get(0);

            for (int key : { 1, 2, 11 })
                if (get(key))
                {
                    elements = multiply(error, elements, get(key));
                    if (!error.empty())
                        return;
                }

            if (elements)
            {
                consume(elements, get(21, 1) == 0);
            }
        }
        if (!error.empty()) return;
    }
    if (offset != total)
    {
        error = "model graph/storage tensor inventory does not cover the weight file: " + path;
        return;
    }
}
}
