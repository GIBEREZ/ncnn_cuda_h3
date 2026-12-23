// SPDX-License-Identifier: Apache-2.0
#include "transformer.h"
#include "condition_tables.h"
#include "h3_config.h"
#include "reference_input.h"
#include "scheduler.h"

#include <algorithm>
#include <cmath>
#include <utility>

namespace h3
{
Transformer::Transformer(
    H3ModelSet& models, Component component, const TransformerLayout& layout, ModulationBank& bank)
    : models_(models)
    , component_(component)
    , bank_(bank)
    , layout_(layout)
{
    const int count = (int)layout.positions.size();
    cos_.create(kDiTRotaryWidth, count, 1);
    sin_.create(kDiTRotaryWidth, count, 1);
    if (cos_.empty() || sin_.empty())
        return;
    constexpr int frequencies = kDiTRotaryWidth / 6;
    float frequency[frequencies];
    for (int j = 0; j < frequencies; j++)
        frequency[j] = 1.f / std::pow(10000.f, (float)j / frequencies);
    for (int i = 0; i < count; i++)
    {
        float* cosine = cos_.channel(0).row(i);
        float* sine = sin_.channel(0).row(i);
        for (int axis = 0; axis < 3; axis++)
            for (int j = 0; j < frequencies; j++)
            {
                const float angle = (float)layout.positions[i][axis] * frequency[j];
                const int offset = axis * frequencies + j;
                cosine[offset] = cosine[offset + kDiTRotaryWidth / 2] = std::cos(angle);
                sine[offset] = sine[offset + kDiTRotaryWidth / 2] = std::sin(angle);
            }
    }
}

bool Transformer::predict(std::string& error, const ncnn::Mat& video, const ncnn::Mat& audio, const ncnn::Mat& text,
    int step, float video_time, float audio_time, ncnn::Mat& video_velocity, ncnn::Mat& audio_velocity)
{
    const int count = (int)layout_.tags.size();
    const int audio_start = layout_.text_rows + layout_.video_rows;
    const auto matches_latent = [](const ncnn::Mat& value, int width, int rows) {
        return !value.empty() && value.dims == 2 && value.w == width && value.h == rows
            && value.elempack == 1 && value.elemsize == sizeof(float);
    };
    if (!matches_latent(video, 4 * kVideoLatentChannels, layout_.video_rows)
        || !matches_latent(audio, kAudioLatentChannels, count - audio_start)
        || text.dims != 2 || text.w != 5120 || text.h != layout_.text_rows || cos_.h != count
        || layout_.condition_video_rows > video.h || layout_.condition_audio_rows > audio.h)
    {
        error = "transformer input shapes do not match the token layout";
        return false;
    }
    std::vector<float> row_times(count, video_time);
    std::fill_n(
        row_times.begin() + layout_.text_rows, layout_.condition_video_rows, std::max(video_time, kConditionTime));
    std::fill(row_times.begin() + audio_start, row_times.end(), audio_time);
    std::fill_n(row_times.begin() + audio_start, layout_.condition_audio_rows, 1.f);
    const auto times = modulation_times(
        video_time, audio_time, layout_.condition_video_rows != 0, layout_.condition_audio_rows != 0);
    const int time_count = (int)times.size();
    ncnn::Mat selector(time_count, count), adaln(time_count * 3, count);
    if (selector.empty() || adaln.empty() || cos_.empty() || sin_.empty())
    {
        error = "cannot allocate transformer inputs";
        return false;
    }
    selector.fill(0.f);
    adaln.fill(0.f);
    for (int i = 0; i < count; i++)
    {
        const int index = (int)(std::lower_bound(times.begin(), times.end(), row_times[i]) - times.begin());
        if (index >= time_count || times[index] != row_times[i]
            || layout_.tags[i] < kVideoTag || layout_.tags[i] > kAudioTag)
        {
            error = "invalid transformer modulation selector";
            return false;
        }
        selector.row(i)[index] = 1.f;
        adaln.row(i)[index * 3 + layout_.tags[i]] = 1.f;
    }

    // Attention keeps the full sequence. The DiT executor tiles only regions
    // where each row is independent of the other rows.
    std::vector<ModelInput> inputs = { { "video", video, true }, { "audio", audio, true }, { "text", text },
        { "adaln_selector", adaln }, { "time_selector", selector }, { "cos", cos_ }, { "sin", sin_ } };
    if (!bank_.bind(error, step, inputs))
        return false;
    std::vector<ncnn::Mat> outputs;
    if (!models_.run_dit(error, component_, inputs, outputs))
        return false;
    if (outputs.size() != 2 || !matches_latent(outputs[0], video.w, video.h)
        || !matches_latent(outputs[1], audio.w, audio.h))
    {
        error = "unexpected transformer velocity shape or precision";
        return false;
    }
    video_velocity = outputs[0];
    audio_velocity = outputs[1];
    return true;
}

namespace
{
double frame_span(int frame)
{
    return (5.0 / 3.0) * (frame % kVaeClipLatents == 0 ? 1.0 : 4.0);
}

std::vector<double> spatial_axis(int dim, double area_root)
{
    const double ratio = dim / area_root;
    const double start = (1.0 - ratio) / 2.0;
    std::vector<double> axis(dim / 2);
    const double step = ((start + ratio) - start) / axis.size();
    for (int i = 0; i < (int)axis.size(); i++)
        axis[i] = (start + i * step) * 32.0;
    return axis;
}

void add_frame(TransformerLayout& layout, double time, const std::vector<double>& ys, const std::vector<double>& xs)
{
    for (double y : ys)
        for (double x : xs)
        {
            layout.positions.push_back({ time, y, x });
            layout.tags.push_back(kVideoTag);
        }
}

void add_video_positions(
    TransformerLayout& layout, double time, int frames, const std::vector<double>& ys, const std::vector<double>& xs)
{
    double elapsed = 0.0;
    for (int t = 0; t < frames; t++)
    {
        add_frame(layout, time + elapsed, ys, xs);
        elapsed += frame_span(t);
    }
}

void add_audio_positions(TransformerLayout& layout, double time, int frames, const std::vector<double>& xs)
{
    for (int c = 0; c < 2; c++)
        for (int t = 0; t < frames; t++)
        {
            layout.positions.push_back({ time + t, 0.0, c == 0 ? xs.front() : xs.back() });
            layout.tags.push_back(kAudioTag);
        }
}
}

TransformerLayout make_transformer_layout(std::vector<int> tags, const std::vector<Condition>& conditions, int width,
    int height, int frames, int audio_frames, bool reference)
{
    TransformerLayout layout, audio_layout;
    layout.tags = std::move(tags);
    layout.text_rows = (int)layout.tags.size();
    size_t rows = layout.tags.size() + size_t(width / 2) * (height / 2) * frames + 2 * audio_frames;
    size_t audio_rows = 0;
    for (const auto& condition : conditions)
    {
        rows += size_t(condition.video.w / 2) * (condition.video.h / 2) * condition.video.d;
        audio_rows += condition.audio.h;
    }
    layout.positions.reserve(rows + audio_rows);
    layout.tags.reserve(rows + audio_rows);
    audio_layout.positions.reserve(audio_rows);
    audio_layout.tags.reserve(audio_rows);
    for (int i = 0; i < layout.text_rows; i++)
        layout.positions.push_back({ (double)i, 0.0, 0.0 });
    const double area = std::sqrt((double)width * height);
    const auto xs = spatial_axis(width, area), ys = spatial_axis(height, area);

    double origin = layout.text_rows;
    double keyframe_origin = origin;
    if (!reference)
        for (const auto& condition : conditions)
            keyframe_origin += condition.audio.h / 2;
    double end = keyframe_origin;
    for (int t = 0; t < frames; t++)
        end += frame_span(t);
    end -= 5.0 / 3.0;

    for (const auto& condition : conditions)
    {
        const int sound = condition.audio.h / 2;
        if (condition.video.empty())
        {
            add_audio_positions(audio_layout, origin, sound, xs);
            origin += sound;
            continue;
        }
        const auto& video = condition.video;
        const double condition_area = std::sqrt((double)video.w * video.h);
        const auto cx = spatial_axis(video.w, condition_area);
        const auto cy = spatial_axis(video.h, condition_area);
        const double start = reference ? origin : keyframe_origin;
        add_video_positions(layout, condition.last_frame ? end : start, video.d, cy, cx);
        add_audio_positions(audio_layout, origin, sound, cx);
        if (reference)
        {
            double span = 1.0;
            if (condition.kind == ReferenceKind::Video)
            {
                span = 0.0;
                for (int t = 0; t < video.d; t++)
                    span += frame_span(t);
            }
            origin += std::max(span, (double)sound);
        }
    }
    layout.condition_video_rows = (int)layout.positions.size() - layout.text_rows;
    add_video_positions(layout, origin, frames, ys, xs);
    layout.video_rows = (int)layout.positions.size() - layout.text_rows;

    layout.condition_audio_rows = (int)audio_layout.positions.size();
    layout.positions.insert(layout.positions.end(), audio_layout.positions.begin(), audio_layout.positions.end());
    layout.tags.insert(layout.tags.end(), audio_layout.tags.begin(), audio_layout.tags.end());
    add_audio_positions(layout, origin, audio_frames, xs);
    return layout;
}

void patchify_video(const ncnn::Mat& video, ncnn::Mat& rows, int start)
{
    for (int t = 0, row = start; t < video.d; t++)
        for (int y = 0; y < video.h; y += 2)
            for (int x = 0; x < video.w; x += 2, row++)
            {
                float* out = rows.row(row);
                for (int c = 0; c < kVideoLatentChannels; c++)
                {
                    const ncnn::Mat frame = video.channel(c).depth(t);
                    *out++ = frame.row(y)[x];
                    *out++ = frame.row(y)[x + 1];
                    *out++ = frame.row(y + 1)[x];
                    *out++ = frame.row(y + 1)[x + 1];
                }
            }
}

ncnn::Mat unpatchify_video(const ncnn::Mat& rows, int start, int width, int height, int frames)
{
    ncnn::Mat video(width, height, frames, kVideoLatentChannels);
    if (video.empty())
        return {};
    for (int t = 0, row = start; t < frames; t++)
        for (int y = 0; y < height; y += 2)
            for (int x = 0; x < width; x += 2, row++)
            {
                const float* input = rows.row(row);
                for (int c = 0; c < kVideoLatentChannels; c++)
                {
                    ncnn::Mat frame = video.channel(c).depth(t);
                    frame.row(y)[x] = *input++;
                    frame.row(y)[x + 1] = *input++;
                    frame.row(y + 1)[x] = *input++;
                    frame.row(y + 1)[x + 1] = *input++;
                }
            }
    return video;
}
}
