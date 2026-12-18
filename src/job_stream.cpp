// SPDX-License-Identifier: Apache-2.0
#include "cli.h"
#include "pipeline.h"

#include <pnnx/src/json.h>

#include <chrono>
#include <cstdio>
#include <exception>
#include <fstream>
#include <iostream>
#include <memory>
#include <utility>

#ifdef _WIN32
#include <io.h>
#else
#include <unistd.h>
#endif

namespace h3::cli
{
namespace
{
using Clock = std::chrono::steady_clock;

bool add_job(std::string& error, const Arguments& common, const pnnx::JsonValue& value, std::vector<BatchJob>& jobs)
{
    if (value.type != pnnx::JsonValue::Array || value.a.empty())
    {
        error = "expected a nonempty array of CLI arguments";
        return false;
    }
    Arguments args = common;
    for (const auto& arg : value.a)
    {
        if (arg.type != pnnx::JsonValue::String || arg.s.find('\0') != std::string::npos)
        {
            error = "job arguments must be strings without embedded NULs";
            return false;
        }
        args.push_back(arg.s);
    }
    BatchJob job;
    job.request.output.clear();
    if (!parse_arguments(error, args, job.config, job.request))
        return false;
    if (!job.config.export_lora.empty() || job.config.bake_modulations >= 0)
    {
        error = "use --export-lora or --bake-modulations in a separate invocation";
        return false;
    }
    jobs.push_back(std::move(job));
    return true;
}

std::string_view trim_line(std::string_view line)
{
    if (line.substr(0, 3) == "\xef\xbb\xbf")
        line.remove_prefix(3);
    const size_t start = line.find_first_not_of(" \t\r");
    if (start == std::string_view::npos)
        return {};
    return line.substr(start, line.find_last_not_of(" \t\r") + 1 - start);
}

bool parse_jobs(
    std::string& error, std::string_view line, const Arguments& common, bool allow_batch, std::vector<BatchJob>& jobs)
{
    pnnx::JsonValue value;
    if (line.empty() || pnnx::parse_json(line.data(), line.size(), value))
    {
        error = "invalid UTF-8 JSON job";
        return false;
    }
    if (allow_batch && value.type == pnnx::JsonValue::Array && !value.a.empty()
        && value.a.front().type == pnnx::JsonValue::Array)
    {
        for (const auto& entry : value.a)
        {
            if (!add_job(error, common, entry, jobs))
            {
                error = "job " + std::to_string(jobs.size() + 1) + ": " + error;
                return false;
            }
        }
        return true;
    }
    return add_job(error, common, value, jobs);
}

bool read_batch(std::string& error, const std::string& path, const Arguments& common, std::vector<BatchJob>& jobs)
{
    std::ifstream file(path, std::ios::binary);
    if (!file)
    {
        error = "cannot open batch file " + path;
        return false;
    }
    std::string line;
    size_t index = 0;
    while (std::getline(file, line))
    {
        ++index;
        const auto text = trim_line(line);
        if (!text.empty() && !parse_jobs(error, text, common, false, jobs))
        {
            error = path + ":" + std::to_string(index) + ": " + error;
            return false;
        }
    }
    if (!file.eof() || file.bad())
        error = "cannot read batch file " + path;
    else if (jobs.empty())
        error = "empty batch file " + path;
    return error.empty();
}

// Keep third-party diagnostics separate from the JSONL protocol, even if a library calls printf.
std::FILE* response_stream()
{
#ifdef _WIN32
    const int fd = _dup(_fileno(stdout));
    if (fd < 0)
        return nullptr;
    if (_dup2(_fileno(stderr), _fileno(stdout)) == 0)
        if (auto* file = _fdopen(fd, "wb"))
            return file;
    _close(fd);
#else
    const int fd = dup(fileno(stdout));
    if (fd < 0)
        return nullptr;
    if (dup2(fileno(stderr), fileno(stdout)) >= 0)
        if (auto* file = fdopen(fd, "w"))
            return file;
    close(fd);
#endif
    return nullptr;
}

void write_string(std::FILE* file, const std::string& text)
{
    std::fputc('"', file);
    for (unsigned char c : text)
    {
        if (c < 0x20)
            std::fprintf(file, "\\u%04x", unsigned(c));
        else
        {
            if (c == '\\' || c == '"')
                std::fputc('\\', file);
            std::fputc(c, file);
        }
    }
    std::fputc('"', file);
}

bool reply(std::FILE* file, const std::vector<BatchJob>& jobs, const std::string& error, Clock::time_point start)
{
    const auto seconds = std::chrono::duration<double>(Clock::now() - start).count();
    std::fprintf(file, "{\"ok\":%s,\"seconds\":%.6f,\"outputs\":[", error.empty() ? "true" : "false", seconds);
    bool first = true;
    if (error.empty())
    {
        for (const auto& job : jobs)
        {
            if (job.config.estimate_memory)
                continue;
            if (!first)
                std::fputc(',', file);
            write_string(file, job.request.output);
            first = false;
        }
    }
    std::fputs("],\"error\":", file);
    write_string(file, error);
    std::fputs("}\n", file);
    return !std::ferror(file) && std::fflush(file) == 0;
}
}

int run_jobs(const Arguments& common, const std::string& batch_file)
{
    std::unique_ptr<std::FILE, decltype(&std::fclose)> responses(response_stream(), &std::fclose);
    if (!responses)
    {
        std::fprintf(stderr, "cannot open JSONL response stream\n");
        return 1;
    }
    InferenceSession session;
    std::string line;
    const bool serve = batch_file.empty();
    while (!serve || std::getline(std::cin, line))
    {
        const auto start = Clock::now();
        const auto text = trim_line(line);
        std::vector<BatchJob> jobs;
        std::string error;
        const bool quit = text == "quit" || text == "\"quit\"";
        try
        {
            if (quit || text == "reset" || text == "\"reset\"")
                session.reset();
            else if (serve ? parse_jobs(error, text, common, true, jobs) : read_batch(error, batch_file, common, jobs))
            {
                if (!session.run(error, jobs))
                {
                    session.reset();
                    if (error.empty())
                        error = "generation failed";
                }
            }
        }
        catch (const std::exception& ex)
        {
            session.reset();
            error = ex.what();
        }
        if (!reply(responses.get(), jobs, error, start))
            return 1;
        if (quit || !serve)
            return error.empty() ? 0 : 1;
    }
    return std::cin.eof() && !std::cin.bad() ? 0 : 1;
}
}
