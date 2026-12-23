// SPDX-License-Identifier: Apache-2.0
#include "pipeline.h"
#include "audio_vae.h"
#include "condition_tables.h"
#include "lora.h"
#include "reference_input.h"
#include "runtime.h"
#include "scheduler.h"
#include "text_encoder.h"
#include "transformer.h"
#include "vae.h"
#include "vae_encoder.h"
#include "video_io.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <limits>
#include <map>
#include <set>

namespace h3
{
namespace
{
using Clock = std::chrono::steady_clock;

struct Clip
{
    MemoryWorkload workload;
    PromptInput prompt;
    std::vector<Condition> conditions;
    std::vector<VisionResult> vision;
    ncnn::Mat grids, text, video, audio;
    std::array<ncnn::Mat, 2> waveform;
    int bank = 0;
    int audio_start = 0;
};

struct Bank
{
    ModulationBank data;
    std::vector<std::vector<float>> schedule;
    int preset = -1;
    bool needs_build = false;
};

bool encode_vision(std::string& error, H3ModelSet& models, std::vector<Clip>& clips)
{
    if (std::none_of(clips.begin(), clips.end(), [](const Clip& clip) { return !clip.prompt.blocks.empty(); }))
        return true;
    VisionEncoder encoder(error, models);
    if (!error.empty())
        return false;

    std::map<const void*, VisionResult> features;
    for (auto& clip : clips)
    {
        auto& blocks = clip.prompt.blocks;
        if (blocks.empty())
            continue;
        clip.grids.create(3, (int)blocks.size());
        if (clip.grids.empty())
        {
            error = "cannot allocate vision grids";
            return false;
        }
        for (size_t i = 0; i < blocks.size(); i++)
        {
            const auto& block = blocks[i];
            const void* key = clips.size() > 1 ? block.frames[0].data : nullptr;
            const int h = block.height / 16, w = block.width / 16;
            float* grid = clip.grids.row((int)i);
            grid[0] = 1.f;
            grid[1] = h;
            grid[2] = w;
            const auto cached = features.find(key);
            if (cached != features.end())
            {
                clip.vision.push_back(cached->second);
                continue;
            }

            const auto pixels = prepare_vision_patches(error, block);
            if (pixels.empty())
                return false;
            auto result = encoder.encode(error, pixels, h, w);
            if (!error.empty())
                return false;
            if (key)
                features.emplace(key, result);
            clip.vision.push_back(std::move(result));
        }
        blocks.clear();
    }
    return true;
}

// Cache one plain-text conditioning result. Image embeddings cannot be keyed
// by their placeholder IDs, and must never enter this cache.
struct TextCache
{
    std::vector<int> ids;
    ncnn::Mat value;
};

bool encode_text(std::string& error, H3ModelSet& models, std::vector<Clip>& clips, TextCache& cache)
{
    TextEncoder encoder(models);
    for (auto& clip : clips)
    {
        const auto& ids = clip.prompt.ids;
        const bool plain = clip.vision.empty() && clip.conditions.empty();
        if (clip.workload.cached_text || (plain && !cache.value.empty() && cache.ids == ids))
        {
            if (!clip.workload.cached_text)
                clip.text = cache.value;
            clip.prompt.ids = {};
            std::fprintf(stderr, "Reusing text conditioning (%d tokens)\n", clip.text.h);
            continue;
        }
        ncnn::Mat input((int)ids.size());
        if (input.empty())
        {
            error = "cannot allocate prompt tokens";
            return false;
        }
        for (int i = 0; i < input.w; i++)
            input[i] = (float)ids[i];
        clip.text = encoder.encode(error, input, clip.vision, clip.grids);
        if (clip.text.empty())
            return false;
        if (plain && clip.text.total() * clip.text.elemsize <= 16 * kMiB)
            cache = { ids, clip.text };
        clip.vision = {};
        clip.grids.release();
        clip.prompt.ids = {};
    }
    return true;
}

bool encode_references(std::string& error, H3ModelSet& models, std::vector<Clip>& clips)
{
    struct EncodedFrame
    {
        ncnn::Mat rgb, latent;
    };
    for (ReferenceKind kind : { ReferenceKind::Image, ReferenceKind::Video })
    {
        std::map<const void*, EncodedFrame> encoded;
        for (auto& clip : clips)
            for (auto& condition : clip.conditions)
            {
                if (condition.kind != kind)
                    continue;
                const void* key = clips.size() > 1 ? condition.frames.front().data : nullptr;
                const auto cached = encoded.find(key);
                if (cached != encoded.end())
                    condition.video = cached->second.latent;
                else
                {
                    condition.video = encode_video(error, models, condition.frames);
                    if (condition.video.empty())
                        return false;
                    if (key)
                        encoded.emplace(key, EncodedFrame { condition.frames.front(), condition.video });
                }
                condition.frames.clear();
            }
    }
    for (auto& clip : clips)
        for (auto& condition : clip.conditions)
        {
            if (condition.samples[0].empty())
                continue;
            condition.audio = encode_audio(error, models, condition.samples);
            if (condition.audio.empty())
                return false;
            condition.samples = {};
        }
    return true;
}

void fill_video_noise(GaussianNoise& noise, ncnn::Mat& video, bool condition)
{
    const size_t channel_size = (size_t)video.w * video.h * video.d;
    std::vector<float> values(channel_size * video.c);
    noise.fill(values.data(), values.size());
    for (int c = 0; c < video.c; c++)
    {
        float* channel = video.channel(c);
        const float* samples = values.data() + c * channel_size;
        if (condition)
            for (size_t i = 0; i < channel_size; i++)
                channel[i] = kConditionTime * channel[i] + (1.f - kConditionTime) * samples[i];
        else
            std::copy_n(samples, channel_size, channel);
    }
}

double elapsed_seconds(Clock::time_point start)
{
    return std::chrono::duration<double>(Clock::now() - start).count();
}

bool video_ok(int status, std::string& error)
{
    if (status == VideoOk)
        return true;
    error = video_error_message(status);
    return false;
}

int aligned_frames(std::string& error, int requested)
{
    if (requested > kMaxClipFrames)
    {
        error = "a segment supports up to " + std::to_string(kMaxClipFrames)
            + " frames. Use intermediate FL2VA keyframes for longer videos";
        return 0;
    }
    if (requested <= kVaeTailFrames)
    {
        error = "aligned frame count must include at least one VAE clip (22 frames)";
        return 0;
    }
    const int align = kVaeTailFrames + kVaeClipFrames - requested % kVaeClipFrames;
    return requested + align % kVaeClipFrames;
}

bool sample_clip(std::string& error, H3ModelSet& models, Component component, ModulationBank& bank,
    const std::vector<float>& video_sigmas, const std::vector<float>& audio_sigmas,
    uint64_t seed, bool shared_keyframes, Clip& clip)
{
    const auto& workload = clip.workload;
    const int width = workload.width, height = workload.height;
    const int latent_frames = video_latent_frames(workload.frames);
    const int audio_frames = workload.audio_frames;
    const bool reference = workload.ref2va;
    auto& conditions = clip.conditions;
    const int latent_w = width / kSpatialScale, latent_h = height / kSpatialScale;
    auto layout = make_transformer_layout(
        std::move(clip.prompt.tags), conditions, latent_w, latent_h, latent_frames, audio_frames, reference);
    ncnn::Mat video(4 * kVideoLatentChannels, layout.video_rows),
        audio(kAudioLatentChannels, layout.condition_audio_rows + 2 * audio_frames);
    ncnn::Mat initial(latent_w, latent_h, latent_frames, kVideoLatentChannels);
    if (video.empty() || audio.empty() || initial.empty())
    {
        error = "cannot allocate sampling latents";
        return false;
    }

    GaussianNoise noise(seed);
    int video_start = 0, audio_start = 0;
    for (auto& condition : conditions)
    {
        if (!condition.video.empty())
        {
            ncnn::Mat noisy = shared_keyframes ? condition.video.clone() : condition.video;
            if (noisy.empty())
            {
                error = "cannot allocate a keyframe latent";
                return false;
            }
            fill_video_noise(noise, noisy, true);
            patchify_video(noisy, video, video_start);
            video_start += condition.video.w * condition.video.h * condition.video.d / 4;
        }
        if (!condition.audio.empty())
        {
            std::memcpy(audio.row(audio_start), condition.audio.data,
                (size_t)condition.audio.w * condition.audio.h * sizeof(float));
            audio_start += condition.audio.h;
        }
    }
    conditions.clear();
    fill_video_noise(noise, initial, false);
    patchify_video(initial, video, video_start);
    initial.release();
    noise.fill(audio.row(audio_start), (size_t)audio.w * (audio.h - audio_start));

    std::fprintf(stderr, "packed rows %d text + %d video + %d audio\n", layout.text_rows, video.h, audio.h);
    Clock::time_point denoise_start;
    {
        Transformer transformer(models, component, layout, bank);
        denoise_start = Clock::now();
        for (int i = 0; i + 1 < (int)video_sigmas.size(); i++)
        {
            const auto step = Clock::now();
            ncnn::Mat video_velocity, audio_velocity;
            const float video_time = 1.f - video_sigmas[i], audio_time = 1.f - audio_sigmas[i];
            if (!transformer.predict(error, video, audio, clip.text, i, video_time, audio_time,
                    video_velocity, audio_velocity))
                return false;

            const size_t count = (size_t)(video.h - video_start) * video.w;
            euler_step(video.row(video_start), video_velocity.row(video_velocity.h - (video.h - video_start)), count,
                video_sigmas[i], video_sigmas[i + 1]);
            const int generated_audio = audio.h - audio_start;
            euler_step(audio.row(audio_start), audio_velocity.row(audio_velocity.h - generated_audio),
                (size_t)audio.w * generated_audio, audio_sigmas[i], audio_sigmas[i + 1]);
            std::fprintf(stderr, "DiT %d/%d %.2f s\n", i + 1, (int)video_sigmas.size() - 1, elapsed_seconds(step));
        }
    }
    layout = {};
    clip.text.release();
    std::fprintf(stderr, "DiT total %.2f s\n", elapsed_seconds(denoise_start));

    clip.audio = audio;
    clip.audio_start = audio_start;
    clip.video = unpatchify_video(video, video_start, latent_w, latent_h, latent_frames);
    if (clip.video.empty())
    {
        error = "cannot allocate video decoder latents";
        return false;
    }
    return true;
}

constexpr float default_video_shift = 12.f, audio_shift = 3.f;

struct Output
{
    size_t first, count;
    int width, height, frames;
};

bool same_adapters(const std::vector<LoraInput>& a, const std::vector<LoraInput>& b)
{
    return a.size() == b.size()
        && std::equal(a.begin(), a.end(), b.begin(),
            [](const LoraInput& x, const LoraInput& y) { return x.path == y.path && x.strength == y.strength; });
}

bool validate_batch(std::string& error, const std::vector<BatchJob>& jobs)
{
    if (jobs.empty())
    {
        error = "empty inference batch";
        return false;
    }
    if (jobs.size() == 1)
        return true;
    const auto& config = jobs.front().config;
    const auto& request = jobs.front().request;
    std::set<std::filesystem::path> outputs;
    for (const auto& job : jobs)
    {
        const auto& c = job.config;
        const auto& r = job.request;
        if (config.model != c.model || config.gpu != c.gpu || config.ram_budget != c.ram_budget
            || config.vram_budget != c.vram_budget || config.dit_residency != c.dit_residency || config.dit_fp16 != c.dit_fp16
            || config.estimate_memory != c.estimate_memory || config.fused_lora != c.fused_lora
            || !c.export_lora.empty() || c.bake_modulations >= 0 || !same_adapters(request.loras, r.loras)
            || request.steps != r.steps || request.steps_explicit != r.steps_explicit
            || (request.workflow == Workflow::ReferenceToVideo) != (r.workflow == Workflow::ReferenceToVideo))
        {
            error = "batch jobs must share model, device, budgets, DiT family, precision, residency, adapters and schedule";
            return false;
        }
        std::error_code ec;
        auto path = std::filesystem::absolute(r.output, ec).lexically_normal();
        if (ec)
        {
            error = "cannot resolve output path " + r.output + ": " + ec.message();
            return false;
        }
        // A writable directory need not allow opening a directory handle
        // (e.g. restricted Windows accounts). Always check lexical aliases.
        const auto parent = std::filesystem::canonical(path.parent_path(), ec);
        if (!ec)
            path = parent / path.filename();
#ifdef _WIN32
        auto native = path.native();
        std::transform(native.begin(), native.end(), native.begin(),
            [](wchar_t ch) { return ch >= L'A' && ch <= L'Z' ? wchar_t(ch + 32) : ch; });
        path = native;
#endif
        if (!outputs.insert(path).second)
        {
            error = "duplicate output path in batch: " + r.output;
            return false;
        }
    }
    return true;
}

bool write_output(
    std::string& error, H3ModelSet& models, const Output& output, const std::string& path, std::vector<Clip>& clips)
{
    MediaWriter muxer;
    if (!video_ok(muxer.open(path, output.width, output.height, output.frames), error))
        return false;
    for (size_t i = 0; i < output.count; i++)
    {
        auto& clip = clips[output.first + i];
        if (!video_ok(muxer.append_audio(clip.waveform, clip.workload.frames), error))
            return false;
        clip.waveform = {};
        bool skip_first = i != 0;
        if (!decode_video(error, models, clip.video,
                [&](std::string& frame_error, const ncnn::Mat& frame)
                {
                    if (skip_first)
                    {
                        skip_first = false;
                        return true;
                    }
                    return video_ok(muxer.write_video(frame), frame_error);
                }))
            return false;
        clip.video.release();
    }
    return video_ok(muxer.finish(), error);
}

bool prepare_job(std::string& error, const BatchJob& job, H3ModelSet& models, const MemorySnapshot& memory, int steps,
    int pi_steps, float video_shift, const std::vector<float>& video_sigmas, const std::vector<float>& audio_sigmas,
    std::array<Bank, 4>& banks, std::vector<Clip>& clips, std::vector<Output>& outputs)
{
    const auto& config = job.config;
    const auto& request = job.request;
    const auto* lora = models.lora();
    const int device = models.device();
    const bool reference = request.workflow == Workflow::ReferenceToVideo;
    const bool bake_only = config.bake_modulations >= 0;
    const auto output_format = video_output_format(request.output);
    if (!bake_only && output_format == VideoFormat::Unknown)
        return video_ok(VideoUnsupportedFormat, error);

    const bool joined = !request.segments.empty();
    const size_t count = joined ? request.segments.size() : 1;
    const size_t first = clips.size();
    clips.resize(first + count);
    int64_t total_frames = 1;
    for (size_t i = 0; i < count; i++)
    {
        const int requested = joined ? request.segments[i].frames : request.frames;
        const int frames = bake_only ? 0 : aligned_frames(error, requested);
        if (!bake_only && !frames)
            return false;
        clips[first + i].workload.frames = frames;
        total_frames += frames - 1;
        if (total_frames > std::numeric_limits<int>::max())
        {
            error = "the joined video has too many frames";
            return false;
        }
    }

    const char* workflow = "t2va";
    if (request.workflow == Workflow::KeyframesToVideo)
        workflow = "fl2va";
    else if (reference)
        workflow = "ref2va";

    if (!bake_only)
    {
        const auto& prompt = joined ? request.segments.front().prompt : request.prompt;
        if (std::any_of(request.segments.begin(), request.segments.end(),
                [&](const KeyframeSegment& segment) { return segment.prompt != prompt; }))
        {
            for (size_t i = 0; i < count; i++)
                std::fprintf(stderr, "prompt[%zu] = %s\n", i + 1, request.segments[i].prompt.c_str());
        }
        else
            std::fprintf(stderr, "prompt = %s\n", prompt.c_str());
        std::fprintf(stderr, "output-path = %s\n", request.output.c_str());
    }
    std::fprintf(stderr, "model = %s\ngpu-id = %d\nworkflow = %s\nsteps = %d\n",
        config.model.c_str(), device, workflow, steps);
    if (!bake_only)
        std::fprintf(stderr, "seed = %llu\n", (unsigned long long)request.seed);
    if (joined)
        std::fprintf(stderr, "FL2VA %zu segments, %lld output frames at %d fps\n", count, (long long)total_frames, kVideoFps);
    if (lora)
        std::fprintf(stderr, "LoRA sampling %s, %d DiT forwards, video shift %.4g, audio shift %.4g\n",
            pi_steps                      ? "pi-H3"
                : lora->simple_schedule() ? "simple Euler"
                                          : "H3 Euler",
            steps - 1, video_shift, audio_shift);
    int width = request.width, height = request.height;
    std::map<std::string, ncnn::Mat> keyframes;
    GenerateRequest clip_request = request;
    clip_request.segments.clear();
    for (size_t i = 0; i < count; i++)
    {
        auto& clip = clips[first + i];
        auto& workload = clip.workload;
        auto& conditions = clip.conditions;
        auto& prompt = clip.prompt;
        const int frames = workload.frames;
        workload.lora = lora;
        workload.base_ram = memory.process_anonymous;
        workload.ref2va = reference;
        workload.steps = steps;
        workload.lossless = output_format == VideoFormat::Matroska;
        workload.pi_modulations = pi_steps != 0;
        bool has_video = bake_only && (config.bake_modulations & 1);
        bool has_audio = bake_only && (config.bake_modulations & 2);
        if (!bake_only)
        {
            if (joined)
            {
                const auto& segment = request.segments[i];
                clip_request.first_image = segment.first_image;
                clip_request.last_image = segment.last_image;
                clip_request.prompt = segment.prompt;
            }
            const uint64_t available = memory.ram_available + memory.process_resident;
            const uint64_t preprocess_limit = config.ram_budget && !config.estimate_memory
                ? std::min(config.ram_budget, available)
                : available;
            if (!prepare_conditions(error, clip_request, width, height, frames, preprocess_limit,
                    conditions, joined ? &keyframes : nullptr))
                return false;
            std::fprintf(stderr, "canvas %dx%d, %d frames at %d fps\n", width, height, frames, kVideoFps);

            workload.width = width;
            workload.height = height;
            workload.frames = frames;
            workload.audio_frames = audio_latent_frames(frames);
            for (const auto& condition : conditions)
            {
                const auto& media = condition.frames;
                workload.references.push_back({ media.empty() ? 0 : media[0].w, media.empty() ? 0 : media[0].h,
                    (int)media.size(), (int)condition.samples[0].size() });
                has_video |= !media.empty();
                has_audio |= !condition.samples[0].empty();
            }

            prompt = prepare_prompt(error, config.model, clip_request.prompt, conditions);
            if (!error.empty())
                return false;
            workload.text_rows = (int)prompt.ids.size();
            for (const auto& block : prompt.blocks)
            {
                const int patches = block.width / 16 * (block.height / 16);
                workload.vision_patches += patches;
                workload.max_vision_patches = std::max(workload.max_vision_patches, patches);
                workload.resized_vision_bytes = std::max(workload.resized_vision_bytes,
                    uint64_t(block.width) * block.height * 3 * (block.frames[0].data == block.frames[1].data ? 1 : 2));
            }
        }
        clip.bank = int(has_video) + 2 * int(has_audio);
        auto& bank = banks[clip.bank];
        if (bank.schedule.empty())
        {
            for (int step = 0; step + 1 < steps; step++)
                bank.schedule.push_back(modulation_times(1.f - video_sigmas[step], 1.f - audio_sigmas[step], has_video, has_audio));

            const bool base_schedule = !pi_steps && video_shift == default_video_shift
                && (!lora || (!lora->simple_schedule() && lora->modulation_key().empty()));
            const bool pi_schedule = (pi_steps == 2 || pi_steps == 4) && steps == pi_steps + 1
                && video_shift == default_video_shift && !has_audio;
            bank.preset = base_schedule || pi_schedule ? clip.bank : -1;
            if (!bank.data.prepare(error, models, reference, bank.schedule, bank.preset,
                    bake_only && bank.preset >= 0, &bank.needs_build))
                return false;
            workload.prepare_modulations = bank.needs_build;
        }
        for (const auto& times : bank.schedule)
        {
            workload.modulation_step_rows.push_back((int)times.size());
            workload.modulation_rows = std::max(workload.modulation_rows, (int)times.size());
        }
    }
    outputs.push_back({ first, count, width, height, int(total_frames) });
    return true;
}
}

struct InferenceSession::Impl
{
    // Model files are immutable for the duration of a session. reset drops
    // both the cached factors and any networks that hold references to them.
    std::string model, fused;
    int gpu = -1;
    bool reference = false;
    bool dit_fp16 = false;
    std::vector<LoraInput> adapters;
    std::unique_ptr<Lora> lora;
    TextCache text;
    std::unique_ptr<H3ModelSet> cached_dit;
    uint64_t cached_dit_bytes = 0;

    void release_cached_dit()
    {
        cached_dit.reset();
        cached_dit_bytes = 0;
    }

    bool matches(const BatchJob& job) const
    {
        return model == job.config.model && gpu == job.config.gpu && fused == job.config.fused_lora
            && dit_fp16 == job.config.dit_fp16 && reference == (job.request.workflow == Workflow::ReferenceToVideo)
            && same_adapters(adapters, job.request.loras);
    }

    bool configure(std::string& error, const BatchJob& job)
    {
        model = job.config.model;
        gpu = job.config.gpu;
        fused = job.config.fused_lora;
        reference = job.request.workflow == Workflow::ReferenceToVideo;
        dit_fp16 = job.config.dit_fp16;
        adapters = job.request.loras;
        if (!adapters.empty())
        {
            lora = std::make_unique<Lora>(error, adapters);
            if (!error.empty() || !lora->configure(error, model, reference))
                return false;
            if (!fused.empty() && !lora->use_exported_core(error, fused))
                return false;
        }
        return true;
    }

    bool execute(std::string& error, const std::vector<BatchJob>& jobs);
};

InferenceSession::InferenceSession() = default;
InferenceSession::~InferenceSession() = default;

void InferenceSession::reset()
{
    impl_.reset();
}

bool InferenceSession::run(std::string& error, const std::vector<BatchJob>& jobs)
{
    error.clear();
    if (!validate_batch(error, jobs))
        return false;
    const auto& first = jobs.front();
    if (!impl_ || !impl_->matches(first) || !first.config.export_lora.empty())
    {
        reset();
        auto state = std::make_unique<Impl>();
        if (!state->configure(error, first))
            return false;
        impl_ = std::move(state);
    }
    if (!first.config.export_lora.empty())
    {
        if (!impl_->lora || !impl_->fused.empty())
        {
            error = "export requires an unfused model and a LoRA";
            return false;
        }
        return impl_->lora->export_core(error, first.config.export_lora, first.config.lora_base);
    }
    if (impl_->execute(error, jobs))
        return true;
    reset();
    return false;
}

bool generate(std::string& error, const RuntimeConfig& config, const GenerateRequest& request)
{
    InferenceSession session;
    return session.run(error, { { config, request } });
}

bool InferenceSession::Impl::execute(std::string& error, const std::vector<BatchJob>& jobs)
{
    const auto start = Clock::now();
    const auto& config = jobs.front().config;
    const auto& request = jobs.front().request;
    const bool bake_only = config.bake_modulations >= 0;
    float video_shift = default_video_shift;
    int steps = request.steps;
    int pi_steps = 0;
    if (lora)
    {
        if (!request.steps_explicit && lora->default_steps())
            steps = lora->default_steps();
        video_shift = lora->video_shift(video_shift, reference);
        pi_steps = lora->pi_steps();
        if (pi_steps < 0)
        {
            if (!request.steps_explicit || (steps != 3 && steps != 5))
            {
                error = "use the original pi-H3 adapter name or specify -l 3 or -l 5";
                return false;
            }
            pi_steps = steps - 1;
        }
    }
    const auto schedule_for = [&](float shift)
    {
        if (pi_steps)
            return pi_sigma_schedule(steps, shift, pi_steps);
        if (lora && lora->simple_schedule())
            return simple_sigma_schedule(steps, shift);
        return sigma_schedule(steps, shift);
    };
    const auto video_sigmas = schedule_for(video_shift);
    const auto audio_sigmas = schedule_for(audio_shift);
    H3ModelSet models(error, config.model, config.gpu);
    if (!error.empty())
        return false;
    models.set_lora(lora.get());
    const int device = models.device();

    const auto memory = query_memory(error, device);
    if (!error.empty())
        return false;
    std::array<Bank, 4> banks;
    std::vector<Clip> clips;
    std::vector<Output> outputs;
    for (const auto& job : jobs)
    {
        if (jobs.size() > 1)
            std::fprintf(stderr, "Batch job %zu/%zu\n", outputs.size() + 1, jobs.size());
        if (!prepare_job(error, job, models, memory, steps, pi_steps, video_shift, video_sigmas, audio_sigmas, banks,
                clips, outputs))
            return false;
    }
    // A previous batch's high-water mark must not consume this job's RAM budget.
    const auto preprocessing_peak = process_resident_memory();
    std::vector<MemoryWorkload> workloads;
    workloads.reserve(clips.size());
    for (auto& clip : clips)
    {
        clip.workload.preprocessing_peak = preprocessing_peak;
        // Pin hits before planning. An earlier clip in this batch may replace
        // the session cache before we encode this clip.
        if (!config.estimate_memory && !text.value.empty() && clip.conditions.empty() && clip.prompt.blocks.empty()
            && clip.prompt.ids == text.ids)
        {
            clip.text = text.value;
            clip.workload.cached_text = true;
        }
        workloads.push_back(clip.workload);
    }
    const auto component = reference ? Component::ReferenceTransformerCore : Component::TransformerCore;
    if (bake_only || config.estimate_memory)
        release_cached_dit();
    auto plan = plan_memory(error, config.model, device, workloads, config.ram_budget, config.vram_budget,
        config.estimate_memory, config.dit_residency, cached_dit_bytes);
    if (!error.empty())
        return false;
    auto& core = plan.stages[size_t(component)];
    if (config.dit_fp16 && (core.int4 || core.w8a8 || core.adapter_bytes))
    {
        error = "--dit-precision fp16 requires a floating-point DiT model";
        return false;
    }
    // Both precisions use two bytes per element. Keep the file and the
    // modulation bank in their original format and convert on upload.
    core.fp16 = config.dit_fp16;
    print_memory_plan(plan, config.estimate_memory);
    if (!plan.feasible)
    {
        if (!config.estimate_memory || config.ram_budget || config.vram_budget
            || config.dit_residency == DitResidency::Required)
        {
            error = plan.failure;
            return false;
        }
        std::fprintf(stderr, "Selected plan exceeds currently available memory. %s\n", plan.failure.c_str());
    }
    if (config.estimate_memory)
        return true;

    // Conditioning can evict an old DiT. Once it has finished, only the
    // decoders need to coexist with the new DiT between requests.
    uint64_t conditioning_peak = 0, decoder_peak = 0;
    for (size_t i = 0; i < plan.stages.size(); ++i)
    {
        const auto& stage = plan.stages[i];
        if (!stage.used || &stage == &core)
            continue;
        auto& peak = (i == size_t(Component::VideoDecoder) || i == size_t(Component::AudioDecoder)) ? decoder_peak
                                                                                                    : conditioning_peak;
        peak = std::max(peak, stage.resident + stage.workspace + stage.largest_layer);
    }
    const bool keep_dit = core.used && core.streamed.empty() && core.resident + decoder_peak <= plan.vram_budget;
    if (cached_dit
        && (!keep_dit || cached_dit_bytes != core.resident || cached_dit_bytes + conditioning_peak > plan.vram_budget
            || conditioning_peak > memory.vram_available))
    {
        release_cached_dit();
    }
    models.set_memory_plan(plan);
    if (!bake_only)
    {
        if (!encode_vision(error, models, clips) || !encode_text(error, models, clips, text)
            || !encode_references(error, models, clips))
            return false;
        models.release();
        std::fprintf(stderr, "conditioning %.2f s\n", elapsed_seconds(start));
    }

    for (auto& bank : banks)
    {
        if (!bank.needs_build)
            continue;
        const auto bank_start = Clock::now();
        if (!bank.data.prepare(error, models, reference, bank.schedule, bank.preset, bake_only && bank.preset >= 0))
            return false;
        std::fprintf(stderr, "modulation bank %.2f s\n", elapsed_seconds(bank_start));
    }
    if (bake_only)
        return true;

    // Release the modulation producer before allocating or reusing the DiT.
    models.release();
    const auto load_start = Clock::now();
    if (keep_dit)
    {
        if (cached_dit)
            std::fprintf(stderr, "Reusing GPU-resident DiT across requests\n");
        else
        {
            cached_dit = std::make_unique<H3ModelSet>(error, config.model, device);
            if (!error.empty())
                return false;
            cached_dit->set_lora(lora.get());
        }
        cached_dit->set_memory_plan(plan);
        cached_dit_bytes = core.resident;
    }
    H3ModelSet& dit = cached_dit ? *cached_dit : models;
    if (!dit.prepare(error, component))
        return false;
    std::fprintf(stderr, "DiT load %.2f s\n", elapsed_seconds(load_start));
    for (size_t j = 0; j < outputs.size(); ++j)
    {
        const auto& item = outputs[j];
        if (outputs.size() > 1)
            std::fprintf(stderr, "Batch DiT %zu/%zu\n", j + 1, outputs.size());
        for (size_t i = 0; i < item.count; ++i)
        {
            auto& clip = clips[item.first + i];
            if (item.count > 1)
                std::fprintf(stderr, "FL2VA segment %zu/%zu\n", i + 1, item.count);
            if (!sample_clip(error, dit, component, banks[clip.bank].data, video_sigmas, audio_sigmas,
                    jobs[j].request.seed, item.count > 1, clip))
                return false;
        }
    }
    models.release();
    if (cached_dit)
    {
        const auto available = query_memory(error, device).vram_available;
        if (!error.empty())
            return false;
        if (available < decoder_peak)
        {
            release_cached_dit();
            std::fprintf(stderr, "Released cached DiT for decoder headroom\n");
        }
    }

    const auto decode_start = Clock::now();
    for (auto& clip : clips)
    {
        clip.waveform = decode_audio(error, models, clip.audio, clip.audio_start, clip.workload.audio_frames);
        clip.audio.release();
        if (clip.waveform[0].empty() || clip.waveform[1].empty())
            return false;
    }

    for (size_t j = 0; j < outputs.size(); ++j)
    {
        if (outputs.size() > 1)
            std::fprintf(stderr, "Batch decode %zu/%zu\n", j + 1, outputs.size());
        if (!write_output(error, models, outputs[j], jobs[j].request.output, clips))
            return false;
    }
    std::fprintf(stderr, "VAE and media output %.2f s, total %.2f s\n", elapsed_seconds(decode_start), elapsed_seconds(start));
    if (outputs.size() > 1)
        std::fprintf(stderr, "Batch %zu jobs, %zu clips, %.2f s/job\n", outputs.size(), clips.size(),
            elapsed_seconds(start) / outputs.size());
    return true;
}
}
