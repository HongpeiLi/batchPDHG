/*
Copyright 2026 Hongpei Li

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

// New problem data or starting points for a state that keeps its matrix and scaling, so that the
// iterates stay a warm start.

#include "batch_pdhg.h"
#include "reduce.h"
#include "utils.h"

#include <math.h>
#include <stdio.h>

// h_lower - shift and h_upper - shift scaled as at the setup, and the terms of the bound norms;
// h_lower and h_upper may be the output arrays.
__global__ void update_constraint_bounds_kernel(const double *h_lower,
                                                const double *h_upper,
                                                const double *__restrict__ shift,
                                                const double *__restrict__ constraint_rescaling,
                                                int rescaling_columns,
                                                int num_constraints,
                                                int columns,
                                                double *constraint_lower,
                                                double *constraint_upper,
                                                double *__restrict__ partial)
{
    __shared__ double shared[REDUCE_BLOCK_Y][REDUCE_BLOCK_X];
    int c = blockIdx.x * REDUCE_BLOCK_X + threadIdx.x;
    double sum_sq = 0.0, max_abs = 0.0;
    if (c < columns)
    {
        for (int row = blockIdx.y * REDUCE_BLOCK_Y + threadIdx.y; row < num_constraints;
             row += gridDim.y * REDUCE_BLOCK_Y)
        {
            int i = row * columns + c;
            double s = shift ? shift[i] : 0.0;
            double lower = h_lower[i] - s;
            double upper = h_upper[i] - s;
            if (isfinite(lower) && lower != upper)
            {
                sum_sq += lower * lower;
                max_abs = fmax(max_abs, fabs(lower));
            }
            if (isfinite(upper))
            {
                sum_sq += upper * upper;
                max_abs = fmax(max_abs, fabs(upper));
            }
            double inv_ei = 1.0 / batch_value_at(constraint_rescaling, rescaling_columns, row, c);
            constraint_lower[i] = lower * inv_ei;
            constraint_upper[i] = upper * inv_ei;
        }
    }
    sum_sq = block_reduce_rows_sum(sum_sq, shared);
    max_abs = block_reduce_rows_max(max_abs, shared);
    if (threadIdx.y == 0 && c < columns)
    {
        partial[(blockIdx.y * 2 + 0) * columns + c] = sum_sq;
        partial[(blockIdx.y * 2 + 1) * columns + c] = max_abs;
    }
}

// objective (original space) scaled as at the setup in place, and the terms of its norms
__global__ void update_objective_vector_kernel(double *__restrict__ objective,
                                               const double *__restrict__ variable_rescaling,
                                               int rescaling_columns,
                                               int num_variables,
                                               int columns,
                                               double *__restrict__ partial)
{
    __shared__ double shared[REDUCE_BLOCK_Y][REDUCE_BLOCK_X];
    int c = blockIdx.x * REDUCE_BLOCK_X + threadIdx.x;
    double sum_sq = 0.0, max_abs = 0.0;
    if (c < columns)
    {
        for (int row = blockIdx.y * REDUCE_BLOCK_Y + threadIdx.y; row < num_variables;
             row += gridDim.y * REDUCE_BLOCK_Y)
        {
            int i = row * columns + c;
            double v = objective[i];
            sum_sq += v * v;
            max_abs = fmax(max_abs, fabs(v));
            objective[i] = v * (1.0 / batch_value_at(variable_rescaling, rescaling_columns, row, c));
        }
    }
    sum_sq = block_reduce_rows_sum(sum_sq, shared);
    max_abs = block_reduce_rows_max(max_abs, shared);
    if (threadIdx.y == 0 && c < columns)
    {
        partial[(blockIdx.y * 2 + 0) * columns + c] = sum_sq;
        partial[(blockIdx.y * 2 + 1) * columns + c] = max_abs;
    }
}

// lower and upper (original space) scaled as at the setup in place
__global__ void update_variable_bounds_kernel(double *__restrict__ lower,
                                              double *__restrict__ upper,
                                              const double *__restrict__ variable_rescaling,
                                              int rescaling_columns,
                                              int num_variables,
                                              int columns)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= num_variables * columns)
        return;
    int row = i / columns;
    double d = batch_value_at(variable_rescaling, rescaling_columns, row, i - row * columns);
    lower[i] *= d;
    upper[i] *= d;
}

// Row b of start (instance-major, original space) scaled as at the setup, in the batch layout; the
// inverse of rescale_solution_kernel.
__global__ void scale_start_kernel(const double *__restrict__ start,
                                   const double *__restrict__ row_rescaling,
                                   int rescaling_columns,
                                   const double *__restrict__ instance_rescaling,
                                   int num_rows,
                                   int batch_size,
                                   double *__restrict__ solution)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < num_rows * batch_size)
    {
        int row = i / batch_size;
        int b = i - row * batch_size;
        solution[i] = start[(size_t)b * num_rows + row] * batch_value_at(row_rescaling, rescaling_columns, row, b) *
            instance_rescaling[b];
    }
}

static void reallocate(double **values, size_t bytes)
{
    CUDA_CHECK(cudaFree(*values));
    CUDA_CHECK(cudaMalloc(values, bytes));
}

void batch_set_constraint_bound_columns(batch_pdhg_solver_state_t *state, int columns)
{
    if (columns == state->constraint_bound_columns)
        return;
    CUDA_CHECK(cudaSetDevice(state->device));
    batch_release_graphs(state);
    const size_t bytes = (size_t)state->num_constraints * columns * sizeof(double);
    reallocate(&state->constraint_lower_bound, bytes);
    reallocate(&state->constraint_upper_bound, bytes);
    state->constraint_bound_columns = columns;
}

static void set_variable_bound_columns(batch_pdhg_solver_state_t *state, int columns)
{
    if (columns == state->variable_bound_columns)
        return;
    batch_release_graphs(state);
    const size_t bytes = (size_t)state->num_variables * columns * sizeof(double);
    reallocate(&state->variable_lower_bound, bytes);
    reallocate(&state->variable_upper_bound, bytes);
    state->variable_bound_columns = columns;
}

static void set_objective_columns(batch_pdhg_solver_state_t *state, int columns)
{
    if (columns == state->objective_columns)
        return;
    batch_release_graphs(state);
    reallocate(&state->objective_vector, (size_t)state->num_variables * columns * sizeof(double));
    state->objective_columns = columns;
}

// norm[b] of every instance from the partial sums of an update kernel (optimality_norm)
static void fetch_norms(batch_pdhg_solver_state_t *state, int groups, int columns, double *norm)
{
    batch_sum_column_partials(state, groups, 2, 1u << 1, columns, state->reduce_result);
    CUDA_CHECK(cudaMemcpyAsync(state->reduce_result_h,
                               state->reduce_result,
                               2 * columns * sizeof(double),
                               cudaMemcpyDeviceToHost,
                               state->stream));
    CUDA_CHECK(cudaStreamSynchronize(state->stream));
    bool linf = state->optimality_norm == BATCH_NORM_TYPE_L_INF;
    for (int b = 0; b < state->batch_size; ++b)
    {
        int c = batch_column(columns, b);
        norm[b] = linf ? state->reduce_result_h[columns + c] : sqrt(state->reduce_result_h[c]);
    }
}

void batch_apply_constraint_bounds(batch_pdhg_solver_state_t *state,
                                   const double *lower,
                                   const double *upper,
                                   const double *shift)
{
    CUDA_CHECK(cudaSetDevice(state->device));
    if (shift)
    {
        batch_set_constraint_bound_columns(state, state->batch_size);
    }
    const int columns = state->constraint_bound_columns;
    const int groups = batch_reduce_groups(state->num_constraints);
    dim3 block(REDUCE_BLOCK_X, REDUCE_BLOCK_Y);
    dim3 grid((columns + REDUCE_BLOCK_X - 1) / REDUCE_BLOCK_X, groups);
    update_constraint_bounds_kernel<<<grid, block, 0, state->stream>>>(lower,
                                                                       upper,
                                                                       shift,
                                                                       state->constraint_rescaling,
                                                                       state->matrix_columns,
                                                                       state->num_constraints,
                                                                       columns,
                                                                       state->constraint_lower_bound,
                                                                       state->constraint_upper_bound,
                                                                       state->reduce_partial);
    CUDA_CHECK(cudaGetLastError());
    fetch_norms(state, groups, columns, state->constraint_bound_norm);
    batch_begin_solve(state);
}

static bool no_nan(const double *v, size_t count)
{
    if (v == NULL)
        return true;
    for (size_t j = 0; j < count; ++j)
        if (isnan(v[j]))
            return false;
    return true;
}

static bool all_finite(const double *v, size_t count)
{
    if (v == NULL)
        return true;
    for (size_t j = 0; j < count; ++j)
        if (!isfinite(v[j]))
            return false;
    return true;
}

// one column for data common to the instances under a common matrix
static int data_columns(const batch_pdhg_solver_state_t *state, bool shared)
{
    return shared && state->matrix_columns == 1 ? 1 : state->batch_size;
}

int batch_update_constraint_bounds(batch_pdhg_solver_state_t *state,
                                   const double *lower,
                                   const double *upper,
                                   bool shared)
{
    const int m = state->num_constraints;
    const size_t count = shared ? (size_t)m : (size_t)m * state->batch_size;
    if (!no_nan(lower, count) || !no_nan(upper, count))
    {
        fprintf(stderr, "Error: constraint bounds must not contain NaN.\n");
        return 1;
    }
    CUDA_CHECK(cudaSetDevice(state->device));
    const int columns = data_columns(state, shared);
    batch_set_constraint_bound_columns(state, columns);
    batch_copy_to_batch_layout(state, state->constraint_lower_bound, lower, m, columns, shared, -INFINITY);
    batch_copy_to_batch_layout(state, state->constraint_upper_bound, upper, m, columns, shared, INFINITY);
    batch_apply_constraint_bounds(state, state->constraint_lower_bound, state->constraint_upper_bound, NULL);
    return 0;
}

int batch_update_variable_bounds(batch_pdhg_solver_state_t *state,
                                 const double *lower,
                                 const double *upper,
                                 bool shared)
{
    const int n = state->num_variables;
    const size_t count = shared ? (size_t)n : (size_t)n * state->batch_size;
    if (!no_nan(lower, count) || !no_nan(upper, count))
    {
        fprintf(stderr, "Error: variable bounds must not contain NaN.\n");
        return 1;
    }
    CUDA_CHECK(cudaSetDevice(state->device));
    const int columns = data_columns(state, shared);
    set_variable_bound_columns(state, columns);
    batch_copy_to_batch_layout(state, state->variable_lower_bound, lower, n, columns, shared, -INFINITY);
    batch_copy_to_batch_layout(state, state->variable_upper_bound, upper, n, columns, shared, INFINITY);
    update_variable_bounds_kernel<<<batch_num_blocks((long long)n * columns), THREADS_PER_BLOCK, 0, state->stream>>>(
        state->variable_lower_bound,
        state->variable_upper_bound,
        state->variable_rescaling,
        state->matrix_columns,
        n,
        columns);
    CUDA_CHECK(cudaGetLastError());
    batch_begin_solve(state);
    return 0;
}

int batch_update_objective_vector(batch_pdhg_solver_state_t *state, const double *objective_vector, bool shared)
{
    const int n = state->num_variables;
    if (!all_finite(objective_vector, shared ? (size_t)n : (size_t)n * state->batch_size))
    {
        fprintf(stderr, "Error: the objective vector must be finite.\n");
        return 1;
    }
    CUDA_CHECK(cudaSetDevice(state->device));
    const int columns = data_columns(state, shared);
    set_objective_columns(state, columns);
    batch_copy_to_batch_layout(state, state->objective_vector, objective_vector, n, columns, shared, 0.0);
    const int groups = batch_reduce_groups(n);
    dim3 block(REDUCE_BLOCK_X, REDUCE_BLOCK_Y);
    dim3 grid((columns + REDUCE_BLOCK_X - 1) / REDUCE_BLOCK_X, groups);
    update_objective_vector_kernel<<<grid, block, 0, state->stream>>>(
        state->objective_vector, state->variable_rescaling, state->matrix_columns, n, columns, state->reduce_partial);
    CUDA_CHECK(cudaGetLastError());
    fetch_norms(state, groups, columns, state->objective_vector_norm);
    batch_begin_solve(state);
    return 0;
}

int batch_set_start(batch_pdhg_solver_state_t *state, const double *primal_start, const double *dual_start)
{
    const int n = state->num_variables, m = state->num_constraints, batch_size = state->batch_size;
    if (!all_finite(primal_start, (size_t)n * batch_size) || !all_finite(dual_start, (size_t)m * batch_size))
    {
        fprintf(stderr, "Error: the starting point must be finite.\n");
        return 1;
    }
    CUDA_CHECK(cudaSetDevice(state->device));
    // cudaMemcpy runs on the legacy default stream, after the kernels that read layout_buffer
    if (primal_start)
    {
        CUDA_CHECK(cudaMemcpy(
            state->layout_buffer, primal_start, (size_t)n * batch_size * sizeof(double), cudaMemcpyHostToDevice));
        scale_start_kernel<<<state->num_blocks_primal_batch, THREADS_PER_BLOCK, 0, state->stream>>>(
            state->layout_buffer,
            state->variable_rescaling,
            state->matrix_columns,
            state->d_constraint_bound_rescaling,
            n,
            batch_size,
            state->pdhg_primal_solution);
    }
    if (dual_start)
    {
        CUDA_CHECK(cudaMemcpy(
            state->layout_buffer, dual_start, (size_t)m * batch_size * sizeof(double), cudaMemcpyHostToDevice));
        scale_start_kernel<<<state->num_blocks_dual_batch, THREADS_PER_BLOCK, 0, state->stream>>>(
            state->layout_buffer,
            state->constraint_rescaling,
            state->matrix_columns,
            state->d_objective_vector_rescaling,
            m,
            batch_size,
            state->pdhg_dual_solution);
    }
    CUDA_CHECK(cudaGetLastError());
    batch_begin_solve(state);
    return 0;
}
