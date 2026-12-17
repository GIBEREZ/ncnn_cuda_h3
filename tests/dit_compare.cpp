// SPDX-License-Identifier: Apache-2.0
// Optional integration check. Only the DiT is loaded and evaluated.
#include <cuda_runtime_api.h>
#include "condition_tables.h"
#include "scheduler.h"
#include "tile_compute.h"
#include "transformer.h"
#include <net.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <utility>

namespace
{
// Exercise the two matrices that overflow INT_MAX without evaluating the
// quadratic attention or generating media. A 28-row pattern crosses tile
// boundaries at different phases. Check the rows on both sides of every seam
// and the final row against an ordinary extractor running only the pattern.
bool long_region(std::string& error, const ncnn::Net& net, const char* first, int length, int cap, int rows)
{
    using namespace h3;
    const auto& layers = net.layers();
    const auto it = std::find_if(layers.begin(), layers.end(), [&](const ncnn::Layer* p) { return p->name == first; });
    if (it == layers.end() || layers.end() - it < length) return false;
    const auto& bottom = (*it)->bottoms;
    const auto& tops = (*(it + length - 1))->tops;
    constexpr int period = 28;
    const int width = length == 2 ? 6 : kDiTWidth;
    std::vector<ncnn::Mat> pattern { ncnn::Mat(width, period, size_t(2)) };
    if (length == 2)
    {
        pattern.emplace_back(6 * kDiTWidth, width, size_t(2));
        pattern.emplace_back(6 * kDiTWidth, 1, size_t(2));
    }
    if (pattern.size() != bottom.size()) return false;
    auto ex = net.create_extractor();
    std::vector<ncnn::CudaMat> inputs;
    for (size_t i = 0; i < pattern.size(); ++i)
    {
        auto& m = pattern[i];
        if (m.empty()) return false;
        for (int r = 0; r < m.h; ++r)
            for (int c = 0; c < m.w; ++c)
            {
                const float value = !i && length == 2 ? float(c == r % width)
                    : float((r * 37 + c * 11 + r * (c % 31)) % 251 - 125) / 128.f;
                m.row<uint16_t>(r)[c] = ncnn::float32_to_bfloat16(value);
            }
        if (ex.input(bottom[i], m)) return false;
        ncnn::Mat x = m;
        if (!i)
        {
            x.create(width, rows, size_t(2));
            if (x.empty()) return false;
            for (int r = 0; r < rows; r += period)
                std::memcpy(x.row<uint16_t>(r), m.data, size_t(std::min(period, rows - r)) * width * 2);
        }
        inputs.emplace_back(x, net.opt.blob_cudaallocator);
        if (inputs.back().empty()) return false;
    }
    std::vector<ncnn::Mat> reference(tops.size());
    for (size_t j = 0; j < tops.size(); ++j)
        if (ex.extract(tops[j], reference[j]) || reference[j].w != kDiTWidth || reference[j].h != period
            || reference[j].elemsize != 2) return false;
    std::vector<ncnn::CudaMat> results;
    if (!run_cuda_tiles(error, layers, it - layers.begin(), length, inputs, results, cap, net.opt)
        || results.size() != reference.size()) return false;
    std::array<uint16_t, kDiTWidth> sample {};
    for (size_t j = 0; j < results.size(); ++j)
    {
        const auto& y = results[j];
        if (y.w != kDiTWidth || y.h != rows || y.elemsize != 2) return false;
        for (int start = 0; start < rows; start += cap)
            for (int r : { start, std::min(start + cap, rows) - 1 })
            {
                auto* data = static_cast<const uint16_t*>(y.gpu_data) + size_t(r) * y.w;
                if (cudaMemcpy(sample.data(), data, sizeof(sample), cudaMemcpyDeviceToHost) != cudaSuccess
                    || std::memcmp(sample.data(), reference[j].row<uint16_t>(r % period), sizeof(sample)))
                {
                    error = std::string(first) + " output mismatch at row " + std::to_string(r);
                    return false;
                }
            }
    }
    std::fprintf(stderr, "%s: %d rows, cap %d, %zu outputs, all boundary rows matched\n",
        first, rows, cap, results.size());
    return true;
}

bool check_long(std::string& error, const std::string& path)
{
    using namespace h3;
    H3ModelSet models(error, path, 0);
    if (!error.empty()) return false;
    MemoryWorkload w;
    w.width = 1920;
    w.height = 1088;
    w.frames = 124;
    w.text_rows = 10;
    w.audio_frames = audio_latent_frames(w.frames);
    auto plan = plan_memory(error, path, 0, {w}, 0, 12288 * kMiB, false);
    if (!error.empty()) return false;
    if (!plan.feasible)
    {
        error = plan.failure;
        return false;
    }
    const auto core = Component::TransformerCore;
    const auto cap = plan.stages[size_t(core)].ffn_rows;
    const int rows = w.text_rows + w.width * w.height / 1024 * video_latent_frames(w.frames) + 2 * w.audio_frames;
    models.set_memory_plan(std::move(plan));
    const auto* net = models.prepare(error, core);
    return net && long_region(error, *net, "adaln_00_expanded", 2, kAdaLNTileRows, rows)
        && long_region(error, *net, "s6_gemm_4", 5, cap, rows);
}

bool compare(const char* name, const ncnn::Mat& reference, const ncnn::Mat& tiled, int width, int rows)
{
    const auto valid = [=](const ncnn::Mat& m) {
        return !m.empty() && m.dims == 2 && m.w == width && m.h == rows && m.elempack == 1
            && m.elemsize == sizeof(float);
    };
    if (!valid(reference) || !valid(tiled))
    {
        std::fprintf(stderr, "%s expected %d x %d FP32\n", name, rows, width);
        return false;
    }
    double norm = 0, sum = 0, peak = 0, tiled_norm = 0;
    int different = 0, outside = 0;
    for (int i = 0; i < rows; ++i)
    {
        const float* a = reference.row(i);
        const float* b = tiled.row(i);
        for (int j = 0; j < width; ++j)
        {
            if (!std::isfinite(a[j]) || !std::isfinite(b[j]))
            {
                std::fprintf(stderr, "%s[%d,%d] nonfinite: %.9g vs %.9g\n", name, i, j, a[j], b[j]);
                return false;
            }
            const double delta = std::abs(double(a[j]) - b[j]);
            different += delta > 0;
            outside += delta > 1e-5 * (1.0 + std::abs(a[j]));
            norm += double(a[j]) * a[j];
            tiled_norm += double(b[j]) * b[j];
            sum += delta * delta;
            peak = std::max(peak, delta);
        }
    }
    if (!norm || !tiled_norm)
    {
        std::fprintf(stderr, "%s returned an all-zero tensor\n", name);
        return false;
    }
    const double relative = std::sqrt(sum / norm);
    std::fprintf(stderr, "%s elements=%d different=%d outside=%d max_abs=%.9g rel_l2=%.9g ref_l2=%.9g\n",
        name, width * rows, different, outside, peak, relative, std::sqrt(norm));
    return !outside && relative <= 1e-5;
}

bool check(std::string& error, const std::string& path)
{
    using namespace h3;
    H3ModelSet models(error, path, 0);
    if (!error.empty())
        return false;
    constexpr Component core = Component::TransformerCore;
    MemoryWorkload w;
    w.width = w.height = 384;
    w.frames = 22;
    w.text_rows = 4;
    w.audio_frames = audio_latent_frames(w.frames);
    w.steps = 2;
    w.modulation_rows = 2;
    w.modulation_step_rows = { w.modulation_rows };
    // Force paging on the INT4 model even on a GPU with ample free VRAM.
    auto plan = plan_memory(error, path, 0, { w }, 0, 10 * 1024 * kMiB, false);
    if (!error.empty())
        return false;
    if (!plan.feasible)
    {
        error = plan.failure;
        return false;
    }
    auto& stage = plan.stages[size_t(core)];
    const auto regions = [&](int n) { return std::count(stage.tile_lengths.begin(), stage.tile_lengths.end(), n); };
    if (regions(2) < kDiTBlocks || regions(5) < kDiTBlocks || stage.streamed.empty())
    {
        error = "expected tiled AdaLN, tiled FFN and paged weights";
        return false;
    }
    stage.ffn_rows = 512;
    const int video_rows = w.width * w.height / 1024 * video_latent_frames(w.frames);
    const int audio_rows = 2 * w.audio_frames;
    const int rows = w.text_rows + video_rows + audio_rows;
    std::fprintf(stderr, "DiT rows=%d FFN tile=%d AdaLN regions=%d FFN regions=%d streamed=%zu\n", rows,
        stage.ffn_rows, int(regions(2)), int(regions(5)), stage.streamed.size());
    models.set_memory_plan(std::move(plan));
    const auto* net = models.prepare(error, core);
    if (!net)
        return false;

    ncnn::Mat video(4 * kVideoLatentChannels, video_rows), audio(kAudioLatentChannels, audio_rows);
    ncnn::Mat text(5120, w.text_rows), adaln(3 * w.modulation_rows, rows), selector(w.modulation_rows, rows);
    ncnn::Mat cosine(96, rows, 1), sine(96, rows, 1);
    if (video.empty() || audio.empty() || text.empty() || adaln.empty() || selector.empty() || cosine.empty()
        || sine.empty())
    {
        error = "cannot allocate synthetic DiT inputs";
        return false;
    }
    GaussianNoise noise(42);
    for (auto* m : { &video, &audio, &text })
        noise.fill(m->row(0), size_t(m->w) * m->h);
    adaln.fill(0.f);
    selector.fill(0.f);
    for (int i = 0; i < rows; ++i)
    {
        const int tag = i < w.text_rows ? kTextTag : i < w.text_rows + video_rows ? kVideoTag : kAudioTag;
        const int time = tag == kAudioTag ? 1 : 0;
        selector.row(i)[time] = 1.f;
        adaln.row(i)[time * 3 + tag] = 1.f;
        for (int j = 0; j < 48; ++j)
        {
            const float angle = float((i + 1) * (j + 1)) / 4096.f;
            cosine.channel(0).row(i)[j] = cosine.channel(0).row(i)[j + 48] = std::cos(angle);
            sine.channel(0).row(i)[j] = sine.channel(0).row(i)[j + 48] = std::sin(angle);
        }
    }
    std::vector<ModelInput> inputs = { { "video", video, true }, { "audio", audio, true }, { "text", text },
        { "adaln_selector", adaln }, { "time_selector", selector }, { "cos", cosine }, { "sin", sine } };
    std::mt19937 rng(2026);
    std::array<std::array<char, 24>, kModulationTables> names {};
    for (int i = 0; i < kModulationTables; ++i)
    {
        const bool final = i == kDiTBlocks;
        std::snprintf(names[i].data(), names[i].size(), "adaln_%02d_raw", i);
        ncnn::Mat table(kDiTWidth * (final ? 2 : 6), w.modulation_rows * (final ? 1 : 3), sizeof(uint16_t));
        if (table.empty())
        {
            error = "cannot allocate synthetic modulation table";
            return false;
        }
        // Small signed odd multiples keep the two gates active in every block.
        auto* data = table.row<uint16_t>(0);
        for (int j = 0; j < table.w * table.h; ++j)
            data[j] = ncnn::float32_to_bfloat16((2 * int(rng() & 255) - 255) / 8192.f);
        inputs.push_back({ final ? "final_raw" : names[i].data(), table });
    }

    std::vector<ncnn::Mat> ref, tiled;
    if (!run_model(error, *net, inputs, { "video_velocity", "audio_velocity" }, ref)
        || !models.run_dit(error, core, inputs, tiled))
        return false;
    if (ref.size() != 2 || tiled.size() != 2)
    {
        error = "expected both video and audio velocity";
        return false;
    }
    const bool video_ok = compare("video", ref[0], tiled[0], video.w, video.h);
    const bool audio_ok = compare("audio", ref[1], tiled[1], audio.w, audio.h);
    return video_ok && audio_ok;
}
}

int main(int argc, char** argv)
{
    const bool large = argc == 3 && std::strcmp(argv[2], "--long") == 0;
    if (argc != 2 && !large)
    {
        std::fprintf(stderr, "Usage: %s model/h3-int4 [--long]\n", argv[0]);
        return 2;
    }
    std::string error;
    if (large ? check_long(error, argv[1]) : check(error, argv[1]))
        return 0;
    if (!error.empty())
        std::fprintf(stderr, "%s\n", error.c_str());
    return 1;
}
