/*
Copyright 2026 Hongpei Li

Derived from cuPDLPx (https://github.com/MIT-Lu-Lab/cuPDLPx),
Copyright 2025 Haihao Lu, licensed under the Apache License, Version 2.0.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
*/

// Modified from cuPDLPx internal/utils.h.

#pragma once

#include "internal_types.h"

#include <limits.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>

#ifdef __cplusplus
extern "C"
{
#endif

#define CUDA_CHECK(call)                                                                                               \
    do                                                                                                                 \
    {                                                                                                                  \
        cudaError_t err = call;                                                                                        \
        if (err != cudaSuccess)                                                                                        \
        {                                                                                                              \
            fprintf(stderr, "CUDA Error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorName(err));                   \
            exit(EXIT_FAILURE);                                                                                        \
        }                                                                                                              \
    } while (0)

#define CUBLAS_CHECK(call)                                                                                             \
    do                                                                                                                 \
    {                                                                                                                  \
        cublasStatus_t status = call;                                                                                  \
        if (status != CUBLAS_STATUS_SUCCESS)                                                                           \
        {                                                                                                              \
            fprintf(stderr, "cuBLAS Error at %s:%d: %s\n", __FILE__, __LINE__, cublasGetStatusName(status));           \
            exit(EXIT_FAILURE);                                                                                        \
        }                                                                                                              \
    } while (0)

#define CUSPARSE_CHECK(call)                                                                                           \
    do                                                                                                                 \
    {                                                                                                                  \
        cusparseStatus_t status = call;                                                                                \
        if (status != CUSPARSE_STATUS_SUCCESS)                                                                         \
        {                                                                                                              \
            fprintf(stderr, "cuSPARSE Error at %s:%d: %s\n", __FILE__, __LINE__, cusparseGetErrorName(status));        \
            exit(EXIT_FAILURE);                                                                                        \
        }                                                                                                              \
    } while (0)

#define THREADS_PER_BLOCK 256

// The kernels index a batch-layout array with int.
#define BATCH_MAX_ENTRIES (INT_MAX - 1024)

// Per-instance reductions: blocks of REDUCE_BLOCK_X instances times REDUCE_BLOCK_Y rows (reduce.h).
#define REDUCE_BLOCK_X 32
#define REDUCE_BLOCK_Y 8
#define REDUCE_MAX_GROUPS 256
#define REDUCE_MAX_QUANTITIES 4

    static inline void *safe_malloc(size_t size)
    {
        void *ptr = malloc(size > 0 ? size : 1);
        if (!ptr)
        {
            perror("Fatal error: malloc failed");
            exit(EXIT_FAILURE);
        }
        return ptr;
    }

    static inline void *safe_calloc(size_t num, size_t size)
    {
        void *ptr = calloc(num > 0 ? num : 1, size > 0 ? size : 1);
        if (!ptr)
        {
            perror("Fatal error: calloc failed");
            exit(EXIT_FAILURE);
        }
        return ptr;
    }

    static inline int batch_num_blocks(long long count)
    {
        return (int)((count + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK);
    }

    double batch_wall_time(void);

    // The largest singular value of every column of the matrix values: the power iteration of cuPDLPx
    // on all columns at once. Returns the number of iterations.
    int batch_estimate_max_singular_values(batch_pdhg_solver_state_t *state,
                                           int max_iterations,
                                           double tolerance,
                                           double *max_singular_value,
                                           sv_estimator_status_t *status);

    // Products with A and A^T on num_columns dense columns: csr_spmm_kernel, cusparseSpMV (one column)
    // or cusparseSpMM.
    void *batch_spmm_ctx_create(cusparseHandle_t sparse_handle,
                                cudaStream_t stream,
                                const cu_sparse_matrix_csr_t *A,
                                const cu_sparse_matrix_csr_t *AT,
                                int num_columns,
                                batch_spmm_backend_t backend,
                                int cusparse_algorithm,
                                bool absolute,
                                const double *ax_x_init,
                                double *ax_y_init,
                                const double *atx_x_init,
                                double *atx_y_init);

    void batch_spmm_ctx_destroy(void *ctx);

    void batch_spmm_Ax(cusparseHandle_t sparse_handle, void *ctx, const double *x, double *y);

    void batch_spmm_ATx(cusparseHandle_t sparse_handle, void *ctx, const double *x, double *y);

    // dest (len x columns) from one host vector (shared) or batch_size instance-major vectors;
    // src == NULL fills fill_value.
    void batch_copy_to_batch_layout(batch_pdhg_solver_state_t *state,
                                    double *dest,
                                    const double *src,
                                    int len,
                                    int columns,
                                    bool shared,
                                    double fill_value);

    batch_variable_data_t batch_variable_data(const batch_pdhg_solver_state_t *state);
    batch_constraint_data_t batch_constraint_data(const batch_pdhg_solver_state_t *state);

    // New constraint bound arrays with columns columns, which the caller fills.
    void batch_set_constraint_bound_columns(batch_pdhg_solver_state_t *state, int columns);

    // Bounds lower - shift and upper - shift (device arrays; a shift makes them per instance), scaled as
    // at the setup, then batch_begin_solve.
    void batch_apply_constraint_bounds(batch_pdhg_solver_state_t *state,
                                       const double *lower,
                                       const double *upper,
                                       const double *shift);

    void batch_release_graphs(batch_pdhg_solver_state_t *state);

    // row groups (gridDim.y) of a per-instance reduction over num_rows rows
    int batch_reduce_groups(int num_rows);

    // result[q * num_columns + c]: the sum, or the max if bit q of max_mask is set, over the row groups
    void batch_sum_column_partials(const batch_pdhg_solver_state_t *state,
                                   int num_groups,
                                   int num_quantities,
                                   unsigned int max_mask,
                                   int num_columns,
                                   double *result);
    void batch_sum_partials(const batch_pdhg_solver_state_t *state,
                            int num_groups,
                            int num_quantities,
                            unsigned int max_mask,
                            double *result);

    // result[c] = sum over the rows of values (num_rows x num_columns)
    void batch_column_sums(
        const batch_pdhg_solver_state_t *state, const double *values, int num_rows, int num_columns, double *result);

    // cuPDLPx should_do_adaptive_restart for instance b
    bool batch_should_do_adaptive_restart(batch_pdhg_solver_state_t *solver_state,
                                          int b,
                                          const batch_restart_parameters_t *restart_params,
                                          int termination_evaluation_frequency);

    void batch_print_initial_info(const batch_pdhg_parameters_t *params, const batch_pdhg_solver_state_t *state);

    void batch_display_iteration_header(const batch_pdhg_parameters_t *params);

    // one row for the instances with checked[b] != 0
    void batch_display_iteration_stats(batch_pdhg_solver_state_t *solver_state,
                                       const batch_pdhg_parameters_t *params,
                                       const unsigned char *checked);

    void batch_final_log(const batch_pdhg_solver_state_t *solver_state, const batch_pdhg_parameters_t *params);

    int batch_get_print_frequency(int iter);

#ifdef __cplusplus
}
#endif

#ifdef __CUDACC__
// column of instance b in an array with columns columns (1 or batch_size)
static __host__ __device__ __forceinline__ int batch_column(int columns, int b)
{
    return columns == 1 ? 0 : b;
}

static __device__ __forceinline__ double batch_value_at(const double *__restrict__ values, int columns, int row, int b)
{
    return values[row * columns + batch_column(columns, b)];
}

static __device__ __forceinline__ double
batch_matrix_value(const double *__restrict__ val, const int *__restrict__ value_map, int value_columns, int p, int v)
{
    long long q = value_map != NULL ? value_map[p] : p;
    return val[q * value_columns + v];
}

// row of M X for column of X, with the matrix of instance b; sums in the order of cuPDLPx
static __device__ __forceinline__ double batch_csr_row_dot(const int *__restrict__ row_ptr,
                                                           const int *__restrict__ col_ind,
                                                           const double *__restrict__ val,
                                                           const int *__restrict__ value_map,
                                                           int value_columns,
                                                           const double *__restrict__ x,
                                                           int row,
                                                           int column,
                                                           int num_columns,
                                                           int b)
{
    const int start = row_ptr[row], end = row_ptr[row + 1];
    double sum = 0.0;
    if (value_columns == 1 && value_map == NULL)
    {
        for (int p = start; p < end; ++p)
            sum += val[p] * x[col_ind[p] * num_columns + column];
    }
    else
    {
        const int v = batch_column(value_columns, b);
        for (int p = start; p < end; ++p)
            sum += batch_matrix_value(val, value_map, value_columns, p, v) * x[col_ind[p] * num_columns + column];
    }
    return sum;
}

// The scaled data of cuPDLPx bit for bit: __dmul_rn keeps the product out of an FMA.
static __device__ __forceinline__ double objective_at(const batch_variable_data_t *v, int row, int b)
{
    return __dmul_rn(batch_value_at(v->objective, v->objective_columns, row, b), v->objective_scale[b]);
}

static __device__ __forceinline__ void
variable_bounds_at(const batch_variable_data_t *v, int row, int b, double *lb, double *ub)
{
    double scale = v->bound_scale[b];
    *lb = __dmul_rn(batch_value_at(v->lower, v->bound_columns, row, b), scale);
    *ub = __dmul_rn(batch_value_at(v->upper, v->bound_columns, row, b), scale);
}

static __device__ __forceinline__ void
variable_data_at(const batch_variable_data_t *v, int row, int b, double *c, double *lb, double *ub)
{
    *c = objective_at(v, row, b);
    variable_bounds_at(v, row, b, lb, ub);
}

static __device__ __forceinline__ void
constraint_data_at(const batch_constraint_data_t *d, int row, int b, double *lb, double *ub)
{
    double scale = d->bound_scale[b];
    *lb = __dmul_rn(batch_value_at(d->lower, d->columns, row, b), scale);
    *ub = __dmul_rn(batch_value_at(d->upper, d->columns, row, b), scale);
}
#endif
