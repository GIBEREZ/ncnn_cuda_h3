// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <array>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <set>
#include <vector>
namespace h3
{
struct MemoryNode
{
    std::string type, name;
    std::vector<std::string> inputs, outputs;
    std::map<int, std::string> parameters;
    std::set<int> quoted_parameters;
    int64_t integer(std::string& error, int key, int64_t fallback = 0) const;
};
struct MemoryGraph
{
    std::vector<MemoryNode> nodes;
    std::map<std::string, size_t> producers;
};
std::shared_ptr<const MemoryGraph> read_memory_graph(std::string& error, const std::string& path);
std::shared_ptr<const MemoryGraph> parse_memory_graph(std::string& error, const std::string& text);
struct WeightSpan
{
    uint64_t offset;
    uint64_t elements; // Logical elements, including both INT4 values in a full byte.
    uint64_t bytes;    // File payload including padding, excluding any storage tag.
    uint32_t tag;
    bool packed_int4 = false; // Untagged, row-packed B; tag 0 alone also denotes FP32.
};
using WeightSpans = std::map<std::string, std::vector<WeightSpan>>;
void inspect_weight_storage(std::string& error, const std::string& path, const MemoryGraph& graph, WeightSpans* spans = nullptr);
}
