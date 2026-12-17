// SPDX-License-Identifier: Apache-2.0
#include "lora_residual.h"

#include <cublas_v2.h>
#include <climits>
#include <cstdio>
#include <map>

namespace h3
{
namespace
{
// Keep each handle private to one host thread and CUDA device. Layers and tiles
// share it without changing the stream or math mode between projections.
struct BlasHandles
{
    std::map<int, cublasHandle_t> handles;

    ~BlasHandles()
    {
        int original;
        if (cudaGetDevice(&original) != cudaSuccess)
            return;
        for (const auto& [device, handle] : handles)
            if (handle && cudaSetDevice(device) == cudaSuccess)
                cublasDestroy(handle);
        cudaSetDevice(original);
    }

    cublasHandle_t get(int device)
    {
        auto& handle = handles[device];
        if (handle)
            return handle;
        cublasHandle_t created = nullptr;
        if (cublasCreate(&created) != CUBLAS_STATUS_SUCCESS)
            return nullptr;
        if (cublasSetStream(created, cudaStreamLegacy) != CUBLAS_STATUS_SUCCESS
            || cublasSetMathMode(created, CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION) != CUBLAS_STATUS_SUCCESS)
        {
            cublasDestroy(created);
            return nullptr;
        }
        return handle = created;
    }
};

template<class T>
bool matrix(const T& x)
{
    return x.dims == 2 && x.elemsize == 2 && x.c == 1 && x.d == 1 && x.w > 0 && x.h > 0
        && x.w <= INT_MAX / x.h && x.cstep >= size_t(x.w) * x.h;
}

bool valid_weight(const ncnn::Mat& x)
{
    return matrix(x) && x.data && x.elempack == 1 && x.n == 1;
}

bool valid_activation(const ncnn::CudaMat& x)
{
    return matrix(x) && x.gpu_data && x.cstep <= x.alloc_bytes / x.elemsize;
}

int upload(const ncnn::Mat& host, ncnn::CudaMat& device)
{
    device.create(host.w, host.h, host.elemsize);
    if (device.empty())
        return -100;
    // External host matrices may end immediately after the last logical element.
    const size_t bytes = size_t(host.w) * host.h * host.elemsize;
    return cudaMemcpy(device.gpu_data, host.data, bytes, cudaMemcpyHostToDevice) == cudaSuccess ? 0 : -1;
}

int project(cublasHandle_t handle, const ncnn::CudaMat& x, const ncnn::CudaMat& weight,
    ncnn::CudaMat& y, float beta)
{
    // Row-major Y = X W^T becomes Y^T = W X^T in cuBLAS column-major storage.
    const float alpha = 1.f;
    const auto status = cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, weight.h, x.h, x.w,
        &alpha, weight.gpu_data, CUDA_R_16BF, weight.w, x.gpu_data, CUDA_R_16BF, x.w,
        &beta, y.gpu_data, CUDA_R_16BF, y.w, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    if (status != CUBLAS_STATUS_SUCCESS)
    {
        std::fprintf(stderr, "LoRA cuBLAS projection %dx%dx%d failed (status %d)\n", x.h, weight.h, x.w, int(status));
        return -1;
    }
    return 0;
}
}

int LoraResidual::load(const ncnn::Mat& down, const ncnn::Mat& up)
{
    if (!valid_weight(down) || !valid_weight(up) || down.h != up.w)
        return -1;
    int device;
    if (cudaGetDevice(&device) != cudaSuccess)
        return -1;
    device_ = -1;
    int ret = upload(down, down_);
    if (!ret)
        ret = upload(up, up_);
    if (ret)
    {
        down_.release();
        up_.release();
        return ret;
    }
    device_ = device;
    return 0;
}

int LoraResidual::add(const ncnn::CudaMat& input, ncnn::CudaMat& output, const ncnn::Option& opt) const
{
    // Two-byte storage alone cannot distinguish FP16 from BF16.
    if (device_ < 0 || !opt.use_bf16_storage || !valid_activation(input) || !valid_activation(output)
        || input.w != down_.w || output.w != up_.h || input.h != output.h || down_.h > INT_MAX / input.h)
        return -1;
    int device;
    if (cudaGetDevice(&device) != cudaSuccess || device != device_)
        return -1;
    static thread_local BlasHandles blas;
    const auto handle = blas.get(device);
    if (!handle)
        return -1;

    // The workspace pool releases this single M x rank buffer in stream order.
    auto* pool = opt.workspace_cudaallocator ? opt.workspace_cudaallocator : ncnn::CudaAllocator::get_device_pool(device);
    ncnn::CudaMat hidden;
    hidden.create(down_.h, input.h, input.elemsize, pool);
    if (hidden.empty())
        return -100;
    const int ret = project(handle, input, down_, hidden, 0.f);
    return ret ? ret : project(handle, hidden, up_, output, 1.f);
}
}
