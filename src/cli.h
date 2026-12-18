// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <string>
#include <string_view>
#include <vector>

namespace h3
{
struct RuntimeConfig;
struct GenerateRequest;

namespace cli
{
using Arguments = std::vector<std::string_view>;

// Single shots and JSONL jobs share the same parser and validation.
bool parse_arguments(std::string& error, const Arguments& args, RuntimeConfig& config, GenerateRequest& request);
int run_jobs(const Arguments& common, const std::string& batch_file);
}
}
