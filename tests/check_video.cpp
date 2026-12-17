// SPDX-License-Identifier: Apache-2.0
#include "audio_io.h"
#include "h3_config.h"
#include "matroska_input.h"
#include "video_io.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <limits>
#include <string_view>

namespace
{
bool positive_integer(std::string_view text, int& value)
{
    const auto end = text.data() + text.size();
    const auto result = std::from_chars(text.data(), end, value);
    return result.ec == std::errc() && result.ptr == end && value > 0;
}

int fail(const std::string& reason)
{
    std::fprintf(stderr, "check_video failed: %s\n", reason.c_str());
    return 1;
}
}

int main(int argc, char** argv)
{
    int width, height, expected;
    if (argc != 5 || !positive_integer(argv[2], width) || !positive_integer(argv[3], height)
        || !positive_integer(argv[4], expected))
    {
        std::fprintf(stderr, "Usage: check_video <video.webm|video.mkv> <width> <height> <frames>\n");
        return 2;
    }
    const std::string path = argv[1];
    // A single clip may end up to half an audio hop short. Allow for resampling rounding as well.
    constexpr int tolerance = h3::kAudioHop / 2 + 2;
    const int64_t samples = int64_t(expected) * h3::kAudioSampleRate / h3::kVideoFps;
    if (samples + tolerance + 1 > std::numeric_limits<int>::max())
        return fail("duration exceeds the audio reader's supported range");

    std::string error;
    {
        // load_audio_samples also accepts mono by duplicating it, so check the original track.
        h3::MatroskaInput input(path);
        if (!input.open(error, path))
            return fail(error);
        const auto* track = static_cast<const mkvparser::AudioTrack*>(input.track(mkvparser::Track::kAudio));
        if (!track || track->GetChannels() != 2)
            return fail("expected a stereo audio track");
    }

    int decoded = 0;
    int low[] = { 255, 255, 255 }, high[] = { 0, 0, 0 };
    // Keep one small placeholder per timestamp instead of retaining every decoded RGB buffer.
    const ncnn::Mat marker(1);
    if (marker.empty())
        return fail("cannot allocate frame marker");
    const auto inspect = [&](std::string& message, const ncnn::Mat& rgb) -> ncnn::Mat
    {
        ++decoded;
        if (rgb.empty() || rgb.w != width || rgb.h != height || rgb.elemsize != 3 || rgb.elempack != 3)
        {
            message = "expected RGB " + std::to_string(width) + "x" + std::to_string(height)
                + " at frame " + std::to_string(decoded) + ", got " + std::to_string(rgb.w) + "x" + std::to_string(rgb.h);
            return {};
        }
        for (int y = 0; y < height; ++y)
        {
            const auto* p = rgb.row<uint8_t>(y);
            for (int x = 0; x < width; ++x)
                for (int c = 0; c < 3; ++c, ++p)
                {
                    low[c] = std::min(low[c], int(*p));
                    high[c] = std::max(high[c], int(*p));
                }
        }
        return marker;
    };
    // Read one beyond each upper bound so a truncated prefix cannot pass as the complete file.
    std::vector<ncnn::Mat> frames;
    if (!h3::load_video_frames(error, path, expected + 1, std::numeric_limits<uint64_t>::max(), inspect, frames))
        return fail(error);
    if (decoded != expected || frames.size() != size_t(expected))
        return fail("expected " + std::to_string(expected) + " frames, decoded " + std::to_string(decoded)
            + " with " + std::to_string(frames.size()) + " frames on the 24 fps timeline");

    std::array<std::vector<float>, 2> audio;
    if (!h3::load_audio_samples(error, path, int(samples + tolerance + 1), true, audio))
        return fail(error);
    if (audio[0].empty() || audio[0].size() != audio[1].size()
        || int64_t(audio[0].size()) < samples - tolerance || int64_t(audio[0].size()) > samples + tolerance)
        return fail("expected " + std::to_string(samples) + " +/- " + std::to_string(tolerance)
            + " samples per channel, received " + std::to_string(audio[0].size()) + " and " + std::to_string(audio[1].size()));
    for (const auto& channel : audio)
        if (!std::all_of(channel.begin(), channel.end(), [](float x) { return std::isfinite(x); }))
            return fail("non-finite decoded audio");

    std::printf("%dx%d, %d frames at %d fps, R[%d,%d] G[%d,%d] B[%d,%d]\n",
        width, height, decoded, h3::kVideoFps, low[0], high[0], low[1], high[1], low[2], high[2]);
    std::printf("Stereo, %d Hz, %zu samples per channel", h3::kAudioSampleRate, audio[0].size());
    for (int c = 0; c < 2; ++c)
    {
        const auto range = std::minmax_element(audio[c].begin(), audio[c].end());
        std::printf(", %c[%g,%g]", c == 0 ? 'L' : 'R', *range.first, *range.second);
    }
    std::puts("");
    return 0;
}
