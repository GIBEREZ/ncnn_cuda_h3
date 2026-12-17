// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cuda_runtime_api.h>
#include <mat.h>

namespace h3
{
class LoraResidual
{
public:
    // Row-major BF16 matrices. The caller folds the scale and any gate permutation into up.
    int load(const ncnn::Mat& down, const ncnn::Mat& up);
    // Add (input * down^T) * up^T to an existing BF16 projection on the legacy stream.
    int add(const ncnn::CudaMat& input, ncnn::CudaMat& output, const ncnn::Option& opt) const;

private:
    ncnn::CudaMat down_, up_;
    int device_ = -1;
};
}
