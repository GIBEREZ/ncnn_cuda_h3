// SPDX-License-Identifier: Apache-2.0
#include "audio_vae.h"
#include "vae.h"
#include "vae_encoder.h"
#include <cmath>
#include <cstdio>

namespace
{
// A 32x32 clip fits in one conv3d_90 tile. Larger frames catch repeated
// input tiles that leave the tensor shape and all values finite.
bool check_temporal_reconstruction(std::string& error, h3::H3ModelSet& models)
{
    constexpr int size = 256;
    constexpr int count = 22;
    std::vector<ncnn::Mat> frames;
    for (int t = 0; t < count; ++t)
    {
        ncnn::Mat rgb(size, size, size_t(3), 3);
        if (rgb.empty()) return false;
        for (int y = 0; y < size; ++y)
        {
            auto* p = rgb.row<unsigned char>(y);
            for (int x = 0; x < size; ++x, p += 3)
            {
                const int dx = x * 64 / size - 19 - t;
                const int dy = y * 64 / size - 30;
                const bool disk = dx * dx + dy * dy < 162;
                p[0] = disk ? 225 : 30 + 192 * x / size;
                p[1] = disk ? 35 : 30 + 192 * y / size;
                p[2] = disk ? 45 : 80 + 3 * t;
            }
        }
        frames.push_back(rgb);
    }

    auto latent = h3::encode_video(error, models, frames);
    if (latent.empty()) return false;
    double squared_error = 0;
    int decoded = 0;
    const auto compare = [&](std::string& message, const ncnn::Mat& rgb)
    {
        if (decoded >= count || rgb.w != size || rgb.h != size || rgb.elemsize != 3 || rgb.elempack != 3)
        {
            message = "unexpected reconstructed video frame";
            return false;
        }
        for (int y = 0; y < size; ++y)
        {
            const auto* input = frames[decoded].row<unsigned char>(y);
            const auto* output = rgb.row<unsigned char>(y);
            for (int i = 0; i < 3 * size; ++i)
            {
                const int diff = int(output[i]) - int(input[i]);
                squared_error += diff * diff;
            }
        }
        ++decoded;
        return true;
    };
    if (!h3::decode_video(error, models, latent, compare)) return false;
    if (decoded != count)
    {
        error = "incomplete reconstructed video";
        return false;
    }
    // The floating-point H3 model yields 37.32 dB here, versus 10.81 dB
    // when the im2col input offset is missing on the second and later tiles.
    const double mse = squared_error / (3.0 * size * size * count);
    if (mse == 0) return true;
    const double psnr = 10 * std::log10(255.0 * 255.0 / mse);
    std::fprintf(stderr, "Temporal VAE: %dx%d, %d frames, PSNR %.4f dB\n", size, size, decoded, psnr);
    if (psnr >= 30.0) return true;
    error = "temporal VAE reconstruction below 30 dB";
    return false;
}

bool check(std::string& error, const char* model)
{
    h3::H3ModelSet models(error, model, 0);
    if (!error.empty()) return false;

    std::vector<ncnn::Mat> frames;
    for (int t = 0; t < 22; ++t)
    {
        ncnn::Mat rgb(32, 32, size_t(3), 3);
        if (rgb.empty()) return false;
        for (int y = 0; y < 32; ++y)
        {
            auto* row = rgb.row<unsigned char>(y);
            for (int x = 0; x < 32; ++x)
            {
                row[3 * x] = 7 * x;
                row[3 * x + 1] = 7 * y;
                row[3 * x + 2] = 11 * t;
            }
        }
        frames.emplace_back(rgb);
        if (t != 0 && t != 21) continue;
        const auto latent = h3::encode_video(error, models, frames);
        const int d = t == 0 ? 1 : 7;
        if (latent.empty() || latent.w != 2 || latent.h != 2 || latent.d != d
            || latent.c != 24 || latent.elemsize != 4) return false;
        for (int c = 0; c < latent.c; ++c)
        {
            const float* channel = latent.channel(c);
            for (int i = 0; i < 4 * d; ++i)
                if (!std::isfinite(channel[i])) return false;
        }
        std::fprintf(stderr, "VAE: %zu frames -> 2x2x%dx24\n", frames.size(), d);
    }

    if (!check_temporal_reconstruction(error, models)) return false;

    std::array<std::vector<float>, 2> audio;
    for (int ch = 0; ch < 2; ++ch)
        for (int i = 0; i < 29573; ++i)
            audio[ch].push_back(0.1f * std::sin((ch + 1) * i * 0.04f));
    const auto rows = h3::encode_audio(error, models, audio);
    if (rows.empty() || rows.w != 32 || rows.h != 74) return false;
    const auto samples = h3::decode_audio(error, models, rows, 0, 37);
    for (const auto& channel : samples)
    {
        if (channel.empty() || channel.w != 29600) return false;
        double sum = 0;
        for (int i = 0; i < channel.w; ++i) sum += channel[i] * channel[i];
        if (!std::isfinite(sum) || sum == 0) return false;
        std::fprintf(stderr, "Audio VAE: %d samples, RMS %.7f\n", channel.w, std::sqrt(sum / channel.w));
    }
    return true;
}
}

int main(int argc, char** argv)
{
    std::string error;
    if (argc == 2 && check(error, argv[1])) return 0;
    std::fprintf(stderr, "VAE test failed: %s\n", argc == 2 ? error.c_str() : "expected model directory");
    return 1;
}
