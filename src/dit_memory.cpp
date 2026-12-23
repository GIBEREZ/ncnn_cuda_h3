// SPDX-License-Identifier: Apache-2.0
#include "dit_memory.h"
#include "memory_budget.h"

#include <algorithm>
#include <climits>
#include <unordered_map>
#include <unordered_set>

namespace h3
{
namespace
{
// Logical token shape. Attention reshapes/permutations preserve the total
// width across heads. All H3 head planes have a 16-byte aligned row stride.
struct Tensor
{
    uint64_t rows, width, scalar = 2;

    uint64_t bytes() const { return (rows * width * scalar + 15) & ~uint64_t(15); }
    bool valid() const
    {
        return rows && width && width <= INT_MAX / rows && bytes() / scalar <= INT_MAX;
    }
};

struct Layout
{
    uint64_t rows, text, video, audio;

    Tensor input(const std::string& name) const
    {
        // At most four distinct times: video, audio and two conditioning times.
        constexpr uint64_t times = 4;
        if (name == "video") return {video, 4 * kVideoLatentChannels, 4};
        if (name == "audio") return {audio, kAudioLatentChannels, 4};
        if (name == "text") return {text, 5120};
        if (name == "cos" || name == "sin") return {rows, 96};
        if (name == "time_selector") return {rows, times};
        if (name == "adaln_selector") return {rows, times * 3};
        if (name == "final_raw") return {times, 2 * kDiTWidth};
        if (name.compare(0, 6, "adaln_") == 0) return {times * 3, 6 * kDiTWidth};
        return {};
    }
};

uint64_t extent(std::string& error, const MemoryNode& node, int key)
{
    const auto value = node.integer(error, key);
    if (value < 0 || value > INT_MAX)
    {
        error = "invalid DiT dimension at " + node.name;
        return 0;
    }
    return static_cast<uint64_t>(value);
}

uint64_t quant_workspace(std::string& error, const MemoryNode& node, uint64_t rows, bool w4a8)
{
    const auto mode = node.integer(error, 18);
    if (!mode) return 0;
    const uint64_t k = extent(error, node, 9);
    const uint64_t n = extent(error, node, 8);
    if (!Tensor{rows, k}.valid() || !Tensor{rows, n}.valid())
    {
        error = "CUDA quantized matrix exceeds the element limit at " + node.name;
        return 0;
    }
    if (mode == 2)
    {
        // Traditional W8A8 may use a cuBLAS int32 accumulator up to 64 MiB.
        const uint64_t product = rows * n * 4;
        return Tensor{rows, k, 1}.bytes() + Tensor{rows, 1, 4}.bytes()
            + (product <= 64 * kMiB ? product : 0);
    }
    if (!w4a8 || mode < 400 || mode > 412) return 0;
    const uint64_t group = 32u << (mode % 10);
    return Tensor{rows, k, 1}.bytes() + Tensor{rows, (k + group - 1) / group, 4}.bytes();
}

// Track storage, not just blob names. Split, contiguous Reshape and an
// exclusive in-place activation do not allocate a new device buffer.
class LiveTensors
{
public:
    uint64_t bytes = 0;
    std::unordered_map<std::string, size_t> uses;
    std::unordered_map<std::string, std::shared_ptr<const Tensor>> blobs;

    bool allocate(const std::string& name, Tensor t)
    {
        if (!t.valid() || !blobs.emplace(name, std::make_shared<Tensor>(t)).second) return false;
        bytes += t.bytes();
        return true;
    }
    void consume(const std::string& name)
    {
        if (--uses.at(name)) return;
        const auto it = blobs.find(name);
        if (it->second.use_count() == 1) bytes -= it->second->bytes();
        blobs.erase(it);
    }
};
}

DitMemoryUsage estimate_dit_memory(std::string& error, const MemoryGraph& graph,
    const std::vector<unsigned char>& tile_lengths, uint64_t rows, uint64_t text_rows, int ffn_rows, bool w4a8,
    uint64_t audio_rows, bool deferred_adaln)
{
    DitMemoryUsage result;
    if (rows > INT_MAX || !text_rows || text_rows >= rows || audio_rows >= rows - text_rows
        || ffn_rows <= 0 || graph.nodes.empty() || tile_lengths.size() != graph.nodes.size())
    {
        error = "invalid DiT token layout or tile plan";
        return {};
    }
    const Layout layout{rows, text_rows, rows - text_rows - audio_rows, audio_rows ? audio_rows : rows - text_rows};
    LiveTensors live;
    std::unordered_set<std::string> pending;
    uint64_t pending_bytes = 0;
    // The executor uploads inputs before visiting layers in file order.
    for (const auto& node : graph.nodes)
    {
        for (const auto& name : node.inputs) ++live.uses[name];
        if (node.type == "Input" && (node.outputs.size() != 1
            || !live.allocate(node.outputs.front(), layout.input(node.outputs.front()))))
        {
            error = "invalid H3 transformer input at " + node.name;
            return {};
        }
    }
    for (size_t index = 0; index < graph.nodes.size();)
    {
        const auto& node = graph.nodes[index];
        const unsigned length = tile_lengths[index] ? tile_lengths[index] : 1;
        if ((length != 1 && length != 2 && length != 5) || length > graph.nodes.size() - index)
        {
            error = "invalid DiT tile range at " + node.name;
            return {};
        }
        const auto& last = graph.nodes[index + length - 1];
        index += length;
        if (node.type == "Input") continue;
        bool modulation = false;
        if (!pending.empty())
        {
            for (const auto& name : node.inputs)
            {
                if (!pending.erase(name))
                    continue;
                modulation = true;
                if (!live.allocate(name, { rows, kDiTWidth }))
                {
                    error = "invalid deferred AdaLN tensor at " + node.name;
                    return {};
                }
            }
        }
        if (node.inputs.empty() || last.outputs.empty()
            || std::any_of(node.inputs.begin(), node.inputs.end(), [&](const std::string& s) { return !live.blobs.count(s); }))
        {
            error = "missing DiT tensor at " + node.name;
            return {};
        }
        const auto& storage = live.blobs.at(node.inputs.front());
        const Tensor x = *storage;
        const auto& op = node.type;
        uint64_t scratch = 0, quant = 0;
        auto emit = [&](const std::string& name, Tensor t) {
            if (!live.allocate(name, t))
                error = "invalid or oversized CUDA tensor " + name + " at " + node.name;
        };
        const auto& out = last.outputs.front();
        if (length == 2)
        {
            // A full-height slice goes to the caller directly. A tiled slice
            // also keeps a complete set of tile outputs for the row copies.
            const uint64_t tile = std::min<uint64_t>(x.rows, kAdaLNTileRows);
            const uint64_t expanded = node.inputs.size() == 3 ? live.blobs.at(node.inputs[1])->width : 0;
            if (last.outputs.size() != 6 || expanded != 6 * kDiTWidth)
            {
                error = "invalid DiT modulation width at " + node.name;
                return {};
            }
            if (deferred_adaln)
            {
                // Slice the small table and bias first. Keep the entire split
                // and the selector in the bound until the last consumer.
                if (!pending.empty() || x.rows != rows)
                {
                    error = "overlapping or inconsistent AdaLN regions at " + node.name;
                    return {};
                }
                pending_bytes
                    = x.bytes() + live.blobs.at(node.inputs[1])->bytes() + live.blobs.at(node.inputs[2])->bytes();
                pending.insert(last.outputs.begin(), last.outputs.end());
            }
            else
            {
                scratch = Tensor { tile, expanded }.bytes() * (tile < x.rows ? 2 : 1);
                for (const auto& name : last.outputs)
                    emit(name, { x.rows, kDiTWidth });
            }
        }
        else if (length == 5)
        {
            const uint64_t tile = std::min(x.rows, static_cast<uint64_t>(ffn_rows));
            const uint64_t f = extent(error, node, 8) / 2;
            const uint64_t d = extent(error, last, 8);
            if (!f || f > INT_MAX / 2 || !Tensor{tile, f * 2}.valid() || !Tensor{x.rows, d}.valid())
            {
                error = "FFN tile exceeds the CUDA matrix element limit at " + node.name;
                return {};
            }
            // Slice keeps its input plus both halves. Swish runs in place
            // and the multiply reuses the first product's storage.
            quant = quant_workspace(error, node, tile, w4a8);
            quant = std::max(quant, quant_workspace(error, last, tile, w4a8));
            scratch = Tensor{tile, 2 * f}.bytes() + 2 * Tensor{tile, f}.bytes()
                + (tile < x.rows ? Tensor{tile, d}.bytes() : 0) + quant;
            emit(out, {x.rows, d});
        }
        else if (op == "Split" || op == "Reshape"
            || ((op == "RMSNorm" || op == "Swish") && storage.use_count() == 1 && live.uses.at(node.inputs[0]) == 1))
        {
            for (const auto& name : node.outputs) live.blobs.emplace(name, storage);
        }
        else if (op == "Gemm")
        {
            // Dynamic B is the per-step AdaLN or final modulation table.
            const uint64_t n = node.integer(error, 5) ? extent(error, node, 8)
                : node.inputs.size() > 1 ? live.blobs.at(node.inputs[1])->width : 0;
            emit(out, {x.rows, n, x.scalar});
            scratch = quant = quant_workspace(error, node, x.rows, w4a8);
        }
        else if (op == "Slice")
        {
            if (node.integer(error, 1) == 2 && node.outputs.size() == 2)
            {
                // RoPE rotates the first 96 features of each head.
                emit(out, {x.rows, 96 * kDiTHeads});
                emit(node.outputs[1], {x.rows, (kDiTHeadWidth - 96) * kDiTHeads});
            }
            else
                for (const auto& name : node.outputs) emit(name, {x.rows, x.width / node.outputs.size()});
        }
        else if (op == "Concat")
        {
            if (node.name == "pack_modalities")
                emit(out, {rows, kDiTWidth});
            else
            {
                uint64_t width = 0;
                for (const auto& name : node.inputs) width += live.blobs.at(name)->width;
                emit(out, {x.rows, width, x.scalar});
            }
        }
        else if (op == "Crop")
        {
            if (node.name == "video_rows") emit(out, {layout.video, x.width});
            else if (node.name == "audio_rows") emit(out, {layout.audio, x.width});
            else if (node.name == "scale_bias_seed") emit(out, {1, 1});
            else if (node.name == "scale_bias_ones") emit(out, {1, kDiTWidth});
            else error = "unknown transformer crop at " + node.name;
        }
        else if (op == "Padding")
            emit(out, {x.rows, x.width + extent(error, node, 2) + extent(error, node, 3)});
        else if (op == "Packing")
            emit(out, {x.rows, x.width, node.integer(error, 3) == 1 ? 4u : 2u});
        else if (op == "SDPA")
        {
            // Below 96 rows, CUDA bypasses cuBLAS and a single 256-key
            // block needs no partials. Otherwise both paths cap scratch.
            scratch = x.rows < 96 ? 0 : 64 * kMiB;
            emit(out, x);
        }
        else if (op == "BinaryOp" || op == "Permute" || op == "RotaryEmbed" || op == "RMSNorm" || op == "Swish")
            emit(out, x);
        else
            error = "unknown H3 transformer operator " + op + " at " + node.name;

        if (!error.empty()) return {};
        // Output is allocated before the last use of each input completes.
        const uint64_t required = live.bytes + scratch + pending_bytes;
        if (pending.empty())
            pending_bytes = 0;
        if (required > result.peak)
        {
            result.peak = required;
            result.peak_layer = node.name;
        }
        result.scratch = std::max(result.scratch, scratch);
        result.quant_scratch = std::max(result.quant_scratch, quant);
        if (length == 2 || modulation)
            result.adaln_peak = std::max(result.adaln_peak, required);
        if (length == 5) result.ffn_peak = std::max(result.ffn_peak, required);
        for (const auto& name : node.inputs) live.consume(name);
    }
    return result;
}
}
