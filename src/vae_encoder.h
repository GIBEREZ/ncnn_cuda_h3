// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "models.h"

namespace h3
{
bool load_temporal_encoder_param(std::string& error, ncnn::Net& net, const std::string& param_path);
ncnn::Mat encode_video(std::string& error, H3ModelSet& models, const std::vector<ncnn::Mat>& frames);
}
