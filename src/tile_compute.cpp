// SPDX-License-Identifier: Apache-2.0
#include <cuda_runtime_api.h>
#include "tile_compute.h"
#include "weight_stream.h"
#include <binaryop_cuda.h>

#include <algorithm>
#include <climits>
#include <memory>

namespace h3
{
bool scale_fp16_residual(ncnn::CudaMat& value, const ncnn::Option& opt)
{
    ncnn::BinaryOp_cuda scale;
    ncnn::ParamDict pd;
    pd.set(0, ncnn::BinaryOp::Operation_MUL);
    pd.set(1, 1);
    pd.set(2, kFp16ResidualScale);
    return value.elemsize == 2 && !scale.load_param(pd) && !scale.forward_inplace(value, opt);
}

namespace
{
using ncnn::CudaMat;

bool matrix(const CudaMat& x)
{
    return x.dims == 2 && x.w > 0 && x.h > 0 && x.d == 1 && x.c == 1 && x.gpu_data
        && (x.elemsize == 2 || x.elemsize == 4) && x.w <= INT_MAX / x.h
        && size_t(x.w) * x.h <= x.alloc_bytes / x.elemsize;
}

// A non-owning contiguous view. The caller holds the allocation for the
// entire loop. Never attach a CudaMat refcount to a shifted device pointer.
CudaMat row_view(const CudaMat& x, int first, int count)
{
    CudaMat view;
    view.dims = 2;
    view.w = x.w;
    view.h = count;
    view.d = view.c = 1;
    view.elemsize = x.elemsize;
    view.cstep = size_t(x.w) * count;
    view.alloc_bytes = view.cstep * x.elemsize;
    view.gpu_data = static_cast<unsigned char*>(x.gpu_data) + size_t(first) * x.w * x.elemsize;
    return view;
}

// The tile buffers are private to this call. Keep their original allocation
// and adjust the logical dimensions for the final short tile. The FFN also
// recycles the up projection after Slice for its narrower gated product.
void reuse(CudaMat& buffer, int width, int rows)
{
    if (buffer.empty())
        return;
    const size_t bytes = ncnn::alignSize(size_t(width) * rows * buffer.elemsize, 16);
    if (bytes > buffer.alloc_bytes || bytes / buffer.elemsize > INT_MAX)
    {
        buffer.release();
        return;
    }
    buffer.w = width;
    buffer.h = rows;
    buffer.cstep = bytes / buffer.elemsize;
}

bool store_tile(std::string& error, const CudaMat& tile, CudaMat& dst, int first, int count, int rows,
    const ncnn::Option& opt)
{
    if (!matrix(tile) || tile.h != count)
    {
        error = "invalid CUDA tile output";
        return false;
    }
    if (count == rows)
    {
        dst = tile;
        return true;
    }
    if (!first)
        dst.create(tile.w, rows, tile.elemsize, opt.blob_cudaallocator);
    if (!matrix(dst) || dst.w != tile.w || dst.h != rows || dst.elemsize != tile.elemsize)
    {
        error = "cannot assemble CUDA tile output " + std::to_string(rows) + " x " + std::to_string(tile.w);
        return false;
    }
    const size_t stride = tile.w * tile.elemsize;
    auto* dest = static_cast<unsigned char*>(dst.gpu_data) + size_t(first) * stride;
    const auto status = cudaMemcpyAsync(dest, tile.gpu_data, size_t(count) * stride, cudaMemcpyDeviceToDevice,
        cudaStreamLegacy);
    if (status != cudaSuccess)
    {
        error = std::string("CUDA tile copy failed: ") + cudaGetErrorString(status);
        return false;
    }
    return true;
}
}

bool run_cuda_tiles(std::string& error, const std::vector<ncnn::Layer*>& layers, size_t begin, size_t length,
    const std::vector<CudaMat>& inputs, std::vector<CudaMat>& outputs, int tile_rows, const ncnn::Option& opt)
{
    const bool ffn = length == 5;
    if ((!ffn && length != 2) || begin > layers.size() || length > layers.size() - begin
        || inputs.size() != (ffn ? 1u : 3u) || !matrix(inputs[0]) || tile_rows <= 0 || &inputs == &outputs)
    {
        error = "invalid CUDA tile range or input";
        return false;
    }
    for (size_t j = 0; j < length; ++j)
        if (!layers[begin + j] || !layers[begin + j]->support_cuda)
        {
            error = "missing CUDA layer in tiled region";
            return false;
        }

    // Pin both projections until the last tile has been submitted. Resident
    // layers already own their weights and require no temporary instance.
    std::unique_ptr<ncnn::Layer> up, down;
    if (ffn && (!pin_streamed_gemm(error, *layers[begin], opt, up)
                   || !pin_streamed_gemm(error, *layers[begin + 4], opt, down)))
        return false;
    const auto& projection = up ? *up : *layers[begin];
    const int rows = inputs[0].h;
    std::vector<CudaMat> args = inputs;
    std::vector<CudaMat> expanded(1), parts(ffn ? 2 : 6), result(ffn ? 1 : 6);
    CudaMat projected;
    int expanded_width = 0;
    for (int first = 0; first < rows;)
    {
        const int count = std::min(tile_rows, rows - first);
        const auto failed = [&](size_t offset) {
            error = "CUDA tile failed at " + layers[begin + offset]->name + " row " + std::to_string(first);
            return false;
        };
        args[0] = row_view(inputs[0], first, count);
        reuse(expanded[0], expanded_width, count);
        if (projection.forward(args, expanded, opt) || !matrix(expanded[0]) || expanded[0].h != count)
            return failed(0);
        expanded_width = expanded[0].w;
        for (auto& part : parts)
            reuse(part, part.w, count);
        if (layers[begin + 1]->forward(expanded, parts, opt))
            return failed(1);
        if (ffn)
        {
            // Scale the linear branch before multiplication. Swish must
            // see its original input. The bias-free down projection then
            // contributes at the same scale as the residual shortcut.
            if (opt.use_fp16_storage && !scale_fp16_residual(parts[0], opt))
                return failed(3);
            if (layers[begin + 2]->forward_inplace(parts[1], opt))
                return failed(2);
            reuse(expanded[0], parts[0].w, count);
            if (layers[begin + 3]->forward(parts, expanded, opt))
                return failed(3);
            reuse(projected, projected.w, count);
            const auto& output_projection = down ? *down : *layers[begin + 4];
            if (output_projection.forward(expanded[0], projected, opt))
                return failed(4);
            if (!store_tile(error, projected, result[0], first, count, rows, opt))
                return false;
        }
        else
        {
            for (size_t i = 0; i < parts.size(); ++i)
                if (!store_tile(error, parts[i], result[i], first, count, rows, opt))
                    return false;
        }
        first += count;
    }
    outputs.swap(result);
    return true;
}
}
