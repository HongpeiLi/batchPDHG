// Copyright 2026 Hongpei Li
//
// Derived from cuPDLPx (https://github.com/MIT-Lu-Lab/cuPDLPx),
// Copyright 2025 Haihao Lu, licensed under the Apache License, Version 2.0.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// Per-instance reductions over the rows of the batch layout: one partial result per block of rows,
// combined in a fixed order by batch_sum_partials.

#ifndef BATCH_PDHG_REDUCE_H
#define BATCH_PDHG_REDUCE_H

#include "utils.h"

static __device__ __forceinline__ double finite_or_zero(double v)
{
    return isfinite(v) ? v : 0.0;
}

// Sum over threadIdx.y, valid where threadIdx.y == 0; every thread of the block must call it.
static __device__ __forceinline__ double block_reduce_rows_sum(double value, double (*shared)[REDUCE_BLOCK_X])
{
    shared[threadIdx.y][threadIdx.x] = value;
    __syncthreads();
    for (int stride = REDUCE_BLOCK_Y / 2; stride > 0; stride >>= 1)
    {
        if (threadIdx.y < stride)
        {
            shared[threadIdx.y][threadIdx.x] += shared[threadIdx.y + stride][threadIdx.x];
        }
        __syncthreads();
    }
    double result = shared[0][threadIdx.x];
    __syncthreads();
    return result;
}

// Maximum of value over threadIdx.y, as block_reduce_rows_sum.
static __device__ __forceinline__ double block_reduce_rows_max(double value, double (*shared)[REDUCE_BLOCK_X])
{
    shared[threadIdx.y][threadIdx.x] = value;
    __syncthreads();
    for (int stride = REDUCE_BLOCK_Y / 2; stride > 0; stride >>= 1)
    {
        if (threadIdx.y < stride)
        {
            shared[threadIdx.y][threadIdx.x] =
                fmax(shared[threadIdx.y][threadIdx.x], shared[threadIdx.y + stride][threadIdx.x]);
        }
        __syncthreads();
    }
    double result = shared[0][threadIdx.x];
    __syncthreads();
    return result;
}

#endif // BATCH_PDHG_REDUCE_H
