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

// Modified from cuPDLPx src/utils.cu.

#include "batch_pdhg.h"
#include "reduce.h"
#include "utils.h"

#include <math.h>
#include <stdint.h>
#include <string.h>
#include <time.h>

double batch_wall_time(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

// Start vector of the power iteration: the numbers of std::normal_distribution<double>(0, 1) with
// std::mt19937 gen(1) in libstdc++, as cuPDLPx draws them.

typedef struct
{
    unsigned int mt[624];
    int index;
    bool has_saved;
    double saved;
} normal_rng_t;

static void normal_rng_seed(normal_rng_t *rng, unsigned int seed)
{
    rng->mt[0] = seed;
    for (int i = 1; i < 624; i++)
    {
        rng->mt[i] = 1812433253u * (rng->mt[i - 1] ^ (rng->mt[i - 1] >> 30)) + (unsigned int)i;
    }
    rng->index = 624;
    rng->has_saved = false;
    rng->saved = 0.0;
}

static unsigned int mt19937_next(normal_rng_t *rng)
{
    if (rng->index >= 624)
    {
        for (int i = 0; i < 624; i++)
        {
            unsigned int y = (rng->mt[i] & 0x80000000u) | (rng->mt[(i + 1) % 624] & 0x7fffffffu);
            unsigned int next = rng->mt[(i + 397) % 624] ^ (y >> 1);
            if (y & 1u)
            {
                next ^= 0x9908b0dfu;
            }
            rng->mt[i] = next;
        }
        rng->index = 0;
    }
    unsigned int y = rng->mt[rng->index++];
    y ^= y >> 11;
    y ^= (y << 7) & 0x9d2c5680u;
    y ^= (y << 15) & 0xefc60000u;
    y ^= y >> 18;
    return y;
}

static double canonical_double(normal_rng_t *rng)
{
    double sum = (double)mt19937_next(rng);
    sum += (double)mt19937_next(rng) * 4294967296.0;
    double ret = sum / 18446744073709551616.0;
    if (ret >= 1.0)
    {
        ret = nextafter(1.0, 0.0);
    }
    return ret;
}

static double normal_double(normal_rng_t *rng)
{
    if (rng->has_saved)
    {
        rng->has_saved = false;
        return rng->saved;
    }
    double x, y, r2;
    do
    {
        x = 2.0 * canonical_double(rng) - 1.0;
        y = 2.0 * canonical_double(rng) - 1.0;
        r2 = x * x + y * y;
    } while (r2 > 1.0 || r2 == 0.0);
    double mult = sqrt(-2.0 * log(r2) / r2);
    rng->saved = x * mult;
    rng->has_saved = true;
    return y * mult;
}

// Power iteration of cuPDLPx (sv_estimator_run without masks) on every column of the matrix
// values; the columns still running are gathered once they are at most half of the batch.

__global__ void
replicate_columns_kernel(const double *__restrict__ v, int num_rows, int columns, double *__restrict__ out)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < num_rows * columns)
        out[i] = v[i / columns];
}

__global__ void column_dot_kernel(
    const double *__restrict__ x, const double *__restrict__ y, int num_rows, int columns, double *__restrict__ partial)
{
    __shared__ double shared[REDUCE_BLOCK_Y][REDUCE_BLOCK_X];
    int c = blockIdx.x * REDUCE_BLOCK_X + threadIdx.x;
    double sum = 0.0;
    if (c < columns)
    {
        for (int row = blockIdx.y * REDUCE_BLOCK_Y + threadIdx.y; row < num_rows; row += gridDim.y * REDUCE_BLOCK_Y)
        {
            int i = row * columns + c;
            sum += x[i] * y[i];
        }
    }
    sum = block_reduce_rows_sum(sum, shared);
    if (threadIdx.y == 0 && c < columns)
        partial[blockIdx.y * columns + c] = sum;
}

__global__ void
scale_columns_kernel(double *__restrict__ x, const double *__restrict__ factor, int num_rows, int columns)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < num_rows * columns)
        x[i] *= factor[i % columns];
}

__global__ void add_kernel(const double *__restrict__ x, int n, double *__restrict__ y)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        y[i] += x[i];
}

__global__ void gather_columns_kernel(const double *__restrict__ in,
                                      int in_columns,
                                      const int *__restrict__ selected,
                                      int out_columns,
                                      long long num_rows,
                                      double *__restrict__ out)
{
    long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= num_rows * out_columns)
        return;
    long long row = t / out_columns;
    int c = (int)(t - row * out_columns);
    out[t] = in[row * in_columns + selected[c]];
}

// dot[c] = x_c^T y_c, on the host
static void
column_dots(batch_pdhg_solver_state_t *state, const double *x, const double *y, int num_rows, int columns, double *dot)
{
    if (columns == 1)
    {
        CUBLAS_CHECK(cublasDdot(state->blas_handle, num_rows, x, 1, y, 1, dot));
        return;
    }
    const int groups = batch_reduce_groups(num_rows);
    dim3 block(REDUCE_BLOCK_X, REDUCE_BLOCK_Y);
    dim3 grid((columns + REDUCE_BLOCK_X - 1) / REDUCE_BLOCK_X, groups);
    column_dot_kernel<<<grid, block, 0, state->stream>>>(x, y, num_rows, columns, state->reduce_partial);
    CUDA_CHECK(cudaGetLastError());
    batch_sum_column_partials(state, groups, 1, 0u, columns, state->reduce_result);
    CUDA_CHECK(
        cudaMemcpyAsync(dot, state->reduce_result, columns * sizeof(double), cudaMemcpyDeviceToHost, state->stream));
    CUDA_CHECK(cudaStreamSynchronize(state->stream));
}

static void column_norms(batch_pdhg_solver_state_t *state, const double *x, int num_rows, int columns, double *norm)
{
    if (columns == 1)
    {
        CUBLAS_CHECK(cublasDnrm2_v2_64(state->blas_handle, num_rows, x, 1, norm));
        return;
    }
    column_dots(state, x, x, num_rows, columns, norm);
    for (int c = 0; c < columns; ++c)
        norm[c] = sqrt(norm[c]);
}

// x_c *= factor[c]; factor_d is a device buffer of columns entries
static void column_scale(
    batch_pdhg_solver_state_t *state, double *x, int num_rows, int columns, const double *factor, double *factor_d)
{
    if (columns == 1)
    {
        CUBLAS_CHECK(cublasDscal(state->blas_handle, num_rows, factor, x, 1));
        return;
    }
    // pageable source: the copy returns once the data is staged
    CUDA_CHECK(cudaMemcpyAsync(factor_d, factor, columns * sizeof(double), cudaMemcpyHostToDevice, state->stream));
    scale_columns_kernel<<<batch_num_blocks((long long)num_rows * columns), THREADS_PER_BLOCK, 0, state->stream>>>(
        x, factor_d, num_rows, columns);
    CUDA_CHECK(cudaGetLastError());
}

static void column_add(batch_pdhg_solver_state_t *state, const double *x, double *y, int num_rows, int columns)
{
    if (columns == 1)
    {
        const double one = 1.0;
        CUBLAS_CHECK(cublasDaxpy(state->blas_handle, num_rows, &one, x, 1, y, 1));
        return;
    }
    add_kernel<<<batch_num_blocks((long long)num_rows * columns), THREADS_PER_BLOCK, 0, state->stream>>>(
        x, num_rows * columns, y);
    CUDA_CHECK(cudaGetLastError());
}

static void stop_column(sv_estimator_status_t *status, int c, sv_estimator_status_t reason, int *num_running)
{
    status[c] = reason;
    --*num_running;
}

int batch_estimate_max_singular_values(batch_pdhg_solver_state_t *state,
                                       int max_iterations,
                                       double tolerance,
                                       double *max_singular_value,
                                       sv_estimator_status_t *status_out)
{
    const cu_sparse_matrix_csr_t *A = state->constraint_matrix, *AT = state->constraint_matrix_t;
    const int m = A->num_rows, n = A->num_cols, nnz = A->num_nonzeros;
    const int columns = state->matrix_columns;

    // the first m * width entries hold the vectors of the running columns
    double *eigenvector_d = NULL, *next_eigenvector_d = NULL, *dual_product_d = NULL, *factor_d = NULL;
    int *selected_d = NULL;
    CUDA_CHECK(cudaMalloc(&eigenvector_d, (size_t)m * columns * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&next_eigenvector_d, (size_t)m * columns * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&dual_product_d, (size_t)n * columns * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&factor_d, columns * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&selected_d, columns * sizeof(int)));

    normal_rng_t rng;
    normal_rng_seed(&rng, 1);
    double *eigenvector_h = (double *)safe_malloc(m * sizeof(double));
    for (int i = 0; i < m; ++i)
    {
        eigenvector_h[i] = normal_double(&rng);
    }
    CUDA_CHECK(cudaMemcpy(dual_product_d, eigenvector_h, m * sizeof(double), cudaMemcpyHostToDevice));
    free(eigenvector_h);
    replicate_columns_kernel<<<batch_num_blocks((long long)m * columns), THREADS_PER_BLOCK, 0, state->stream>>>(
        dual_product_d, m, columns, eigenvector_d);
    CUDA_CHECK(cudaGetLastError());

    // one column takes cusparseSpMV, as cuPDLPx
    int width = columns;
    cu_sparse_matrix_csr_t A_columns = *A, AT_columns = *AT;
    double *gathered_values = NULL;
    const batch_spmm_backend_t backend = columns == 1 ? BATCH_SPMM_CUSPARSE : BATCH_SPMM_FUSED;
    void *spmm_ctx = batch_spmm_ctx_create(state->sparse_handle,
                                           state->stream,
                                           &A_columns,
                                           &AT_columns,
                                           width,
                                           backend,
                                           0,
                                           false,
                                           dual_product_d,
                                           eigenvector_d,
                                           next_eigenvector_d,
                                           dual_product_d);

    sv_estimator_status_t *status = (sv_estimator_status_t *)safe_malloc(columns * sizeof(sv_estimator_status_t));
    double *squared = (double *)safe_malloc(columns * sizeof(double)); // max_singular_value^2 per column
    int *column_of = (int *)safe_malloc(columns * sizeof(int));        // matrix column of every vector column
    int *selected = (int *)safe_malloc(columns * sizeof(int));
    double *values = (double *)safe_malloc(columns * sizeof(double));
    for (int c = 0; c < columns; ++c)
    {
        status[c] = SV_ESTIMATOR_MAX_ITER;
        squared[c] = 1.0;
        column_of[c] = c;
    }
    int num_running = columns, iterations = 0;
    for (int it = 0; it < max_iterations && num_running > 0; ++it)
    {
        if (num_running <= width / 2)
        {
            int r = 0;
            for (int j = 0; j < width; ++j)
            {
                if (status[column_of[j]] == SV_ESTIMATOR_MAX_ITER)
                    selected[r++] = j;
            }
            CUDA_CHECK(cudaMemcpyAsync(selected_d, selected, r * sizeof(int), cudaMemcpyHostToDevice, state->stream));
            gather_columns_kernel<<<batch_num_blocks((long long)m * r), THREADS_PER_BLOCK, 0, state->stream>>>(
                eigenvector_d, width, selected_d, r, m, next_eigenvector_d);
            double *narrower = NULL;
            CUDA_CHECK(cudaMalloc(&narrower, (size_t)nnz * r * sizeof(double)));
            gather_columns_kernel<<<batch_num_blocks((long long)nnz * r), THREADS_PER_BLOCK, 0, state->stream>>>(
                A_columns.val, width, selected_d, r, nnz, narrower);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaStreamSynchronize(state->stream));
            double *swap = eigenvector_d;
            eigenvector_d = next_eigenvector_d;
            next_eigenvector_d = swap;
            if (gathered_values)
                CUDA_CHECK(cudaFree(gathered_values));
            gathered_values = narrower;
            for (int j = 0; j < r; ++j)
                column_of[j] = column_of[selected[j]];
            width = r;
            A_columns.val = AT_columns.val = gathered_values;
            A_columns.value_columns = AT_columns.value_columns = width;
            batch_spmm_ctx_destroy(spmm_ctx);
            spmm_ctx = batch_spmm_ctx_create(state->sparse_handle,
                                             state->stream,
                                             &A_columns,
                                             &AT_columns,
                                             width,
                                             backend,
                                             0,
                                             false,
                                             NULL,
                                             NULL,
                                             NULL,
                                             NULL);
        }
        iterations = it + 1;
        CUDA_CHECK(cudaMemcpyAsync(next_eigenvector_d,
                                   eigenvector_d,
                                   (size_t)m * width * sizeof(double),
                                   cudaMemcpyDeviceToDevice,
                                   state->stream));
        column_norms(state, next_eigenvector_d, m, width, values);
        for (int j = 0; j < width; ++j)
        {
            const int c = column_of[j];
            const double norm = values[j];
            values[j] = 0.0; // the factor of a stopped column
            if (status[c] != SV_ESTIMATOR_MAX_ITER)
                continue;
            if (!isfinite(norm) || norm <= 0.0)
                stop_column(status, c, SV_ESTIMATOR_DEGENERATE, &num_running);
            else
                values[j] = 1.0 / norm;
        }
        if (num_running == 0)
            break;
        column_scale(state, next_eigenvector_d, m, width, values, factor_d);

        batch_spmm_ATx(state->sparse_handle, spmm_ctx, next_eigenvector_d, dual_product_d);
        batch_spmm_Ax(state->sparse_handle, spmm_ctx, dual_product_d, eigenvector_d);

        column_dots(state, next_eigenvector_d, eigenvector_d, m, width, values);
        for (int j = 0; j < width; ++j)
        {
            const int c = column_of[j];
            const double value = values[j];
            values[j] = 0.0;
            if (status[c] != SV_ESTIMATOR_MAX_ITER)
                continue;
            if (!isfinite(value) || value <= 0.0)
            {
                stop_column(status, c, SV_ESTIMATOR_DEGENERATE, &num_running);
                continue;
            }
            squared[c] = value;
            values[j] = -value;
        }
        if (num_running == 0)
            break;
        column_scale(state, next_eigenvector_d, m, width, values, factor_d);
        column_add(state, eigenvector_d, next_eigenvector_d, m, width);

        column_norms(state, next_eigenvector_d, m, width, values);
        for (int j = 0; j < width; ++j)
        {
            const int c = column_of[j];
            if (status[c] != SV_ESTIMATOR_MAX_ITER)
                continue;
            if (!isfinite(values[j]))
                stop_column(status, c, SV_ESTIMATOR_DEGENERATE, &num_running);
            /* Use an absolute test above max_singular_value_squared = 1 and a relative test below it;
               a purely absolute test is vacuously satisfied for operators with norm far below 1. */
            else if (values[j] < tolerance * fmin(1.0, squared[c]))
                stop_column(status, c, SV_ESTIMATOR_CONVERGED, &num_running);
        }
    }
    for (int c = 0; c < columns; ++c)
    {
        max_singular_value[c] = status[c] == SV_ESTIMATOR_DEGENERATE ? 0.0 : sqrt(squared[c]);
        if (status_out)
            status_out[c] = status[c];
    }

    batch_spmm_ctx_destroy(spmm_ctx);
    if (gathered_values)
        CUDA_CHECK(cudaFree(gathered_values));
    free(status);
    free(squared);
    free(column_of);
    free(selected);
    free(values);
    CUDA_CHECK(cudaFree(eigenvector_d));
    CUDA_CHECK(cudaFree(next_eigenvector_d));
    CUDA_CHECK(cudaFree(dual_product_d));
    CUDA_CHECK(cudaFree(factor_d));
    CUDA_CHECK(cudaFree(selected_d));
    return iterations;
}

__global__ void copy_to_batch_layout_kernel(
    const double *__restrict__ src, double *__restrict__ dest, int len, int columns, bool shared)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < len * columns)
    {
        int row = i / columns;
        int c = i - row * columns;
        dest[i] = shared ? src[row] : src[c * len + row];
    }
}

__global__ void fill_kernel(double *__restrict__ x, int n, double value)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        x[i] = value;
}

void batch_copy_to_batch_layout(batch_pdhg_solver_state_t *state,
                                double *dest,
                                const double *src,
                                int len,
                                int columns,
                                bool shared,
                                double fill_value)
{
    const int total = len * columns;
    const int blocks = batch_num_blocks(total);
    if (src == NULL)
    {
        fill_kernel<<<blocks, THREADS_PER_BLOCK, 0, state->stream>>>(dest, total, fill_value);
    }
    else
    {
        // cudaMemcpy runs on the legacy default stream, after the kernels that read layout_buffer
        size_t count = shared ? (size_t)len : (size_t)total;
        CUDA_CHECK(cudaMemcpy(state->layout_buffer, src, count * sizeof(double), cudaMemcpyHostToDevice));
        copy_to_batch_layout_kernel<<<blocks, THREADS_PER_BLOCK, 0, state->stream>>>(
            state->layout_buffer, dest, len, columns, shared);
    }
    CUDA_CHECK(cudaGetLastError());
}

batch_variable_data_t batch_variable_data(const batch_pdhg_solver_state_t *state)
{
    batch_variable_data_t v;
    v.objective = state->objective_vector;
    v.lower = state->variable_lower_bound;
    v.upper = state->variable_upper_bound;
    v.objective_columns = state->objective_columns;
    v.bound_columns = state->variable_bound_columns;
    v.objective_scale = state->d_objective_vector_rescaling;
    v.bound_scale = state->d_constraint_bound_rescaling;
    return v;
}

batch_constraint_data_t batch_constraint_data(const batch_pdhg_solver_state_t *state)
{
    batch_constraint_data_t d;
    d.lower = state->constraint_lower_bound;
    d.upper = state->constraint_upper_bound;
    d.columns = state->constraint_bound_columns;
    d.bound_scale = state->d_constraint_bound_rescaling;
    return d;
}

int batch_reduce_groups(int num_rows)
{
    int groups = (num_rows + REDUCE_BLOCK_Y - 1) / REDUCE_BLOCK_Y;
    if (groups > REDUCE_MAX_GROUPS)
        groups = REDUCE_MAX_GROUPS;
    if (groups < 1)
        groups = 1;
    return groups;
}

__global__ void sum_partials_kernel(const double *__restrict__ partial,
                                    double *__restrict__ result,
                                    int num_groups,
                                    int num_quantities,
                                    int columns,
                                    unsigned int max_mask)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < num_quantities * columns)
    {
        int q = i / columns;
        int c = i - q * columns;
        bool is_max = (max_mask >> q) & 1u;
        double acc = 0.0;
        for (int g = 0; g < num_groups; ++g)
        {
            double v = partial[(g * num_quantities + q) * columns + c];
            acc = is_max ? fmax(acc, v) : acc + v;
        }
        result[q * columns + c] = acc;
    }
}

void batch_sum_column_partials(const batch_pdhg_solver_state_t *state,
                               int num_groups,
                               int num_quantities,
                               unsigned int max_mask,
                               int num_columns,
                               double *result)
{
    sum_partials_kernel<<<batch_num_blocks(num_quantities * num_columns), THREADS_PER_BLOCK, 0, state->stream>>>(
        state->reduce_partial, result, num_groups, num_quantities, num_columns, max_mask);
    CUDA_CHECK(cudaGetLastError());
}

void batch_sum_partials(
    const batch_pdhg_solver_state_t *state, int num_groups, int num_quantities, unsigned int max_mask, double *result)
{
    batch_sum_column_partials(state, num_groups, num_quantities, max_mask, state->batch_size, result);
}

__global__ void
column_sum_kernel(const double *__restrict__ values, int num_rows, int columns, double *__restrict__ partial)
{
    __shared__ double shared[REDUCE_BLOCK_Y][REDUCE_BLOCK_X];
    int c = blockIdx.x * REDUCE_BLOCK_X + threadIdx.x;
    double sum = 0.0;
    if (c < columns)
    {
        for (int row = blockIdx.y * REDUCE_BLOCK_Y + threadIdx.y; row < num_rows; row += gridDim.y * REDUCE_BLOCK_Y)
        {
            sum += values[row * columns + c];
        }
    }
    sum = block_reduce_rows_sum(sum, shared);
    if (threadIdx.y == 0 && c < columns)
    {
        partial[blockIdx.y * columns + c] = sum;
    }
}

void batch_column_sums(
    const batch_pdhg_solver_state_t *state, const double *values, int num_rows, int num_columns, double *result)
{
    const int groups = batch_reduce_groups(num_rows);
    dim3 grid((num_columns + REDUCE_BLOCK_X - 1) / REDUCE_BLOCK_X, groups);
    dim3 block(REDUCE_BLOCK_X, REDUCE_BLOCK_Y);
    column_sum_kernel<<<grid, block, 0, state->stream>>>(values, num_rows, num_columns, state->reduce_partial);
    CUDA_CHECK(cudaGetLastError());
    batch_sum_column_partials(state, groups, 1, 0u, num_columns, result);
}

void batch_set_default_parameters(batch_pdhg_parameters_t *params)
{
    memset(params, 0, sizeof(*params));
    params->geometric_mean_iterations = 12;
    params->l_inf_ruiz_iterations = 10;
    params->has_pock_chambolle_alpha = true;
    params->pock_chambolle_alpha = 1.0;
    params->bound_objective_rescaling = true;
    params->verbose = false;
    params->termination_evaluation_frequency = 200;
    params->reflection_coefficient = 1.0;
    params->sv_max_iter = 5000;
    params->sv_tol = 1e-4;

    params->termination_criteria.eps_optimal_relative = 1e-4;
    params->termination_criteria.eps_feasible_relative = 1e-4;
    params->termination_criteria.eps_infeasible_relative = 1e-8;
    params->termination_criteria.infeasible_ray_objective_margin = 1e-8;
    params->termination_criteria.time_sec_limit = 3600.0;
    params->termination_criteria.iteration_limit = INT32_MAX;

    params->restart_params.artificial_restart_threshold = 0.36;
    params->restart_params.sufficient_reduction_for_restart = 0.2;
    params->restart_params.necessary_reduction_for_restart = 0.5;
    params->restart_params.k_p = 0.99;
    params->restart_params.k_i = 0.01;
    params->restart_params.k_d = 0.0;
    params->restart_params.i_smooth = 0.3;

    params->optimality_norm = BATCH_NORM_TYPE_L2;
    params->infeasibility_detection = BATCH_INFEASIBILITY_DETECTION_FINAL;

    params->device = 0;
    params->spmm_backend = BATCH_SPMM_FUSED;
    params->cusparse_spmm_algorithm = 0;
    params->use_cuda_graph = true;
    params->max_singular_value = 0.0;
    params->sv_estimate = BATCH_SV_POWER_ITERATION;
}

int batch_get_device_count(void)
{
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess)
    {
        cudaGetLastError();
        return 0;
    }
    return count;
}

const char *batch_termination_reason_to_string(batch_termination_reason_t reason)
{
    switch (reason)
    {
        case BATCH_TERMINATION_REASON_OPTIMAL:
            return "OPTIMAL";
        case BATCH_TERMINATION_REASON_PRIMAL_INFEASIBLE:
            return "PRIMAL_INFEASIBLE";
        case BATCH_TERMINATION_REASON_DUAL_INFEASIBLE:
            return "DUAL_INFEASIBLE";
        case BATCH_TERMINATION_REASON_INFEASIBLE_OR_UNBOUNDED:
            return "INFEASIBLE_OR_UNBOUNDED";
        case BATCH_TERMINATION_REASON_TIME_LIMIT:
            return "TIME_LIMIT";
        case BATCH_TERMINATION_REASON_ITERATION_LIMIT:
            return "ITERATION_LIMIT";
        case BATCH_TERMINATION_REASON_UNSPECIFIED:
            return "UNSPECIFIED";
        default:
            return "UNKNOWN";
    }
}

bool batch_should_do_adaptive_restart(batch_pdhg_solver_state_t *solver_state,
                                      int b,
                                      const batch_restart_parameters_t *restart_params,
                                      int termination_evaluation_frequency)
{
    bool do_restart = false;
    if (solver_state->total_count == termination_evaluation_frequency)
    {
        /* inner_count == total_count at the first check, so the long-inner-loop criterion holds */
        do_restart = true;
    }
    else if (solver_state->total_count > termination_evaluation_frequency)
    {
        if (solver_state->fixed_point_error[b] <=
            restart_params->sufficient_reduction_for_restart * solver_state->initial_fixed_point_error[b])
        {
            do_restart = true; // sufficient decay
        }
        else if (solver_state->fixed_point_error[b] <=
                     restart_params->necessary_reduction_for_restart * solver_state->initial_fixed_point_error[b] &&
                 solver_state->fixed_point_error[b] > solver_state->last_trial_fixed_point_error[b])
        {
            do_restart = true; // necessary decay + no local progress
        }
        else if (solver_state->inner_count[b] >=
                 restart_params->artificial_restart_threshold * solver_state->total_count)
        {
            do_restart = true; // long inner loop
        }
    }
    solver_state->last_trial_fixed_point_error[b] = solver_state->fixed_point_error[b];
    return do_restart;
}

static void print_rule(int width)
{
    for (int i = 0; i < width; ++i)
        putchar('-');
    putchar('\n');
}

#define ITERATION_TABLE_WIDTH 80

void batch_print_initial_info(const batch_pdhg_parameters_t *params, const batch_pdhg_solver_state_t *state)
{
    if (!params->verbose)
    {
        return;
    }
    print_rule(ITERATION_TABLE_WIDTH);
    printf("batchPDHG: batched PDHG for LPs with one constraint matrix pattern (derived from cuPDLPx)\n");
    print_rule(ITERATION_TABLE_WIDTH);
    printf("Problem: %d instances of %d rows, %d columns, %d nonzeros (%s matrix)\n",
           state->batch_size,
           state->num_constraints,
           state->num_variables,
           state->constraint_matrix->num_nonzeros,
           state->matrix_columns == 1 ? "shared" : "per-instance");
    printf("Settings:\n");
    printf("  iter_limit         : %d\n", params->termination_criteria.iteration_limit);
    printf("  time_limit         : %.2f sec\n", params->termination_criteria.time_sec_limit);
    printf("  eps_opt            : %.1e\n", params->termination_criteria.eps_optimal_relative);
    printf("  eps_feas           : %.1e\n", params->termination_criteria.eps_feasible_relative);
    printf("  evaluation_freq    : %d\n", params->termination_evaluation_frequency);
    printf("  spmm_backend       : %s\n", state->spmm_backend == BATCH_SPMM_FUSED ? "fused" : "cusparseSpMM");
    if (params->infeasibility_detection == BATCH_INFEASIBILITY_DETECTION_OFF ||
        params->termination_criteria.eps_infeasible_relative <= 0.0)
        printf("  infeasibility      : off\n");
    else
        printf("  infeasibility      : %s, eps %.1e\n",
               params->infeasibility_detection == BATCH_INFEASIBILITY_DETECTION_ON ? "every check" : "at the limit",
               params->termination_criteria.eps_infeasible_relative);
}

void batch_display_iteration_header(const batch_pdhg_parameters_t *params)
{
    if (!params->verbose)
    {
        return;
    }
    printf("\n*: restart triggered (at least one instance)\n");
    print_rule(ITERATION_TABLE_WIDTH);
    printf(
        " %s | %s | %s | %s \n", "   runtime    ", " instances  ", "max relative residuals ", "median rel residuals  ");
    printf(" %s %s | %s %s | %s %s %s | %s %s %s \n",
           "  iter",
           "  time ",
           "active",
           "  opt ",
           " pr res",
           " du res",
           "  gap  ",
           " pr res",
           " du res",
           "  gap  ");
    print_rule(ITERATION_TABLE_WIDTH);
}

static int compare_double(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static double checked_median(const double *values, const unsigned char *checked, int batch_size, double *work)
{
    int count = 0;
    for (int b = 0; b < batch_size; ++b)
        if (checked[b])
            work[count++] = values[b];
    if (count == 0)
        return 0.0;
    qsort(work, count, sizeof(double), compare_double);
    return work[count / 2];
}

static double checked_max(const double *values, const unsigned char *checked, int batch_size)
{
    double result = 0.0;
    for (int b = 0; b < batch_size; ++b)
        if (checked[b] && values[b] > result)
            result = values[b];
    return result;
}

void batch_display_iteration_stats(batch_pdhg_solver_state_t *state,
                                   const batch_pdhg_parameters_t *params,
                                   const unsigned char *checked)
{
    if (!params->verbose)
    {
        return;
    }
    if (state->total_count % batch_get_print_frequency(state->total_count) == 0)
    {
        /* a leading star marks that at least one restart happened since the previous row */
        char restart_marker = state->total_restart_count > state->logged_restart_count ? '*' : ' ';
        state->logged_restart_count = state->total_restart_count;
        const int batch_size = state->batch_size;
        int active = 0, optimal = 0;
        for (int b = 0; b < batch_size; ++b)
        {
            active += state->active[b] ? 1 : 0;
            optimal += state->termination_reason[b] == BATCH_TERMINATION_REASON_OPTIMAL ? 1 : 0;
        }
        double *work = (double *)safe_malloc(batch_size * sizeof(double));
        printf("%c%6d %.1e | %6d %6d | %.1e %.1e %.1e | %.1e %.1e %.1e \n",
               restart_marker,
               state->total_count,
               state->cumulative_time_sec,
               active,
               optimal,
               checked_max(state->relative_primal_residual, checked, batch_size),
               checked_max(state->relative_dual_residual, checked, batch_size),
               checked_max(state->relative_objective_gap, checked, batch_size),
               checked_median(state->relative_primal_residual, checked, batch_size, work),
               checked_median(state->relative_dual_residual, checked, batch_size, work),
               checked_median(state->relative_objective_gap, checked, batch_size, work));
        free(work);
    }
}

void batch_final_log(const batch_pdhg_solver_state_t *state, const batch_pdhg_parameters_t *params)
{
    if (!params->verbose)
    {
        return;
    }
    const int batch_size = state->batch_size;
    int count[BATCH_TERMINATION_REASON_ITERATION_LIMIT + 1] = {0};
    int min_iterations = INT32_MAX, max_iterations = 0;
    double max_primal = 0.0, max_dual = 0.0, max_gap = 0.0;
    for (int b = 0; b < batch_size; ++b)
    {
        count[state->termination_reason[b]]++;
        if (state->iteration_count[b] < min_iterations)
            min_iterations = state->iteration_count[b];
        if (state->iteration_count[b] > max_iterations)
            max_iterations = state->iteration_count[b];
        if (state->termination_reason[b] == BATCH_TERMINATION_REASON_PRIMAL_INFEASIBLE ||
            state->termination_reason[b] == BATCH_TERMINATION_REASON_DUAL_INFEASIBLE)
            continue; // the residuals of an infeasible instance mean nothing
        max_primal = fmax(max_primal, state->relative_primal_residual[b]);
        max_dual = fmax(max_dual, state->relative_dual_residual[b]);
        max_gap = fmax(max_gap, state->relative_objective_gap[b]);
    }
    print_rule(ITERATION_TABLE_WIDTH);
    printf("Solution Summary\n");
    printf("  Status                 : %d OPTIMAL, %d PRIMAL_INFEASIBLE, %d DUAL_INFEASIBLE, %d ITERATION_LIMIT, "
           "%d TIME_LIMIT of %d instances\n",
           count[BATCH_TERMINATION_REASON_OPTIMAL],
           count[BATCH_TERMINATION_REASON_PRIMAL_INFEASIBLE],
           count[BATCH_TERMINATION_REASON_DUAL_INFEASIBLE],
           count[BATCH_TERMINATION_REASON_ITERATION_LIMIT],
           count[BATCH_TERMINATION_REASON_TIME_LIMIT],
           batch_size);
    printf("  Precondition time      : %.5g sec\n", state->rescaling_time_sec);
    printf("  Solve time             : %.3g sec\n", state->cumulative_time_sec);
    printf("  Iterations             : %d (instances %d to %d)\n", state->total_count, min_iterations, max_iterations);
    printf("  Objective gap          : %.3e (max over instances not infeasible)\n", max_gap);
    printf("  Primal infeas          : %.3e (max over instances not infeasible)\n", max_primal);
    printf("  Dual infeas            : %.3e (max over instances not infeasible)\n", max_dual);
}

int batch_get_print_frequency(int iter)
{
    int step = 10;
    long long threshold = 1000;

    while (iter >= threshold)
    {
        step *= 10;
        threshold *= 10;
    }
    return step;
}
