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

// Modified from cuPDLPx src/preconditioner.cu. The kernels run on the (row, column) entries of the
// matrix values; the vectors are scaled once, by the cumulative factors.

#include "preconditioner.h"
#include "utils.h"

#include <math.h>
#include <time.h>

#define SCALING_EPSILON 1e-12
// Bound on the geometric-mean multipliers; keeps the scaling finite for pathological rows.
#define GEOMETRIC_MEAN_MULTIPLIER_MAX 1e20
// Largest lane group of the geometric-mean kernel: one warp per row.
#define MAX_LOG2_VECTOR_WIDTH 5
#define MAX_SCALE_BLOCKS (1 << 22)

__global__ void scale_rows_kernel(double *__restrict__ values,
                                  int num_rows,
                                  int columns,
                                  const double *__restrict__ rescaling,
                                  int rescaling_columns,
                                  bool inverse);
__global__ void scale_csr_nnz_kernel(const int *__restrict__ constraint_row_ind,
                                     const int *__restrict__ constraint_col_ind,
                                     double *__restrict__ constraint_matrix_val,
                                     int columns,
                                     const double *__restrict__ inverse_variable_rescaling,
                                     const double *__restrict__ inverse_constraint_rescaling,
                                     int nnz);
__global__ void compute_csr_row_absmax_kernel(const int *__restrict__ row_ptr,
                                              const double *__restrict__ matrix_vals,
                                              const int *__restrict__ value_map,
                                              int columns,
                                              int num_rows,
                                              double *__restrict__ row_absmax_values);
__global__ void compute_csr_row_powsum_kernel(const int *__restrict__ row_ptr,
                                              const double *__restrict__ matrix_vals,
                                              const int *__restrict__ value_map,
                                              int columns,
                                              int num_rows,
                                              double degree,
                                              double *__restrict__ row_powsum_values);
__global__ void clamp_sqrt_and_accum_kernel(double *__restrict__ scaling_factors,
                                            double *__restrict__ inverse_scaling_factors,
                                            double *__restrict__ cumulative_rescaling,
                                            int num_variables);
__global__ void compute_bound_contrib_kernel(const double *__restrict__ constraint_lower_bound,
                                             const double *__restrict__ constraint_upper_bound,
                                             int num_constraints,
                                             double *__restrict__ contrib);
__global__ void compute_square_kernel(const double *__restrict__ x, int n, double *__restrict__ squares);
__global__ void scale_by_instance_kernel(double *__restrict__ x,
                                         int num_rows,
                                         int batch_size,
                                         const double *__restrict__ instance_scale);
__global__ void fill_ones_kernel(double *__restrict__ x, int num_variables);
__global__ void max_csr_row_length_kernel(const int *__restrict__ row_ptr, int num_rows, int *__restrict__ result);
__global__ void geometric_mean_iteration_kernel(const int *__restrict__ row_ptr,
                                                const int *__restrict__ col_ind,
                                                const double *__restrict__ matrix_vals,
                                                const int *__restrict__ value_map,
                                                int columns,
                                                int num_rows,
                                                int log2_width,
                                                const double *__restrict__ other_multiplier,
                                                double *__restrict__ multiplier);
__global__ void geometric_mean_finalize_kernel(const double *__restrict__ multiplier,
                                               double *__restrict__ scaling_factors,
                                               double *__restrict__ cumulative_rescaling,
                                               int n);

static void scale_problem(batch_pdhg_solver_state_t *state,
                          const double *inverse_constraint_rescaling,
                          const double *inverse_variable_rescaling);
static void ruiz_rescaling(batch_pdhg_solver_state_t *state,
                           int num_iterations,
                           rescale_info_t *rescale_info,
                           double *constraint_rescaling,
                           double *variable_rescaling,
                           double *inverse_constraint_rescaling,
                           double *inverse_variable_rescaling);
static void geometric_mean_rescaling(batch_pdhg_solver_state_t *state,
                                     int num_iterations,
                                     rescale_info_t *rescale_info,
                                     double *constraint_rescaling,
                                     double *variable_rescaling,
                                     double *inverse_constraint_rescaling,
                                     double *inverse_variable_rescaling);
static void pock_chambolle_rescaling(batch_pdhg_solver_state_t *state,
                                     const double alpha,
                                     rescale_info_t *rescale_info,
                                     double *constraint_rescaling,
                                     double *variable_rescaling,
                                     double *inverse_constraint_rescaling,
                                     double *inverse_variable_rescaling);
static void scale_rows(
    batch_pdhg_solver_state_t *state, double *values, int num_rows, int columns, const double *rescaling, bool inverse);
static void scale_vectors(batch_pdhg_solver_state_t *state, const rescale_info_t *rescale_info);
static void copy_instance_scales_to_device(batch_pdhg_solver_state_t *state, const rescale_info_t *rescale_info);
static void bound_objective_rescaling(batch_pdhg_solver_state_t *state, rescale_info_t *rescale_info);

// One step of the diagonal scaling scales the matrix; scale_vectors scales the vectors once.
static void scale_problem(batch_pdhg_solver_state_t *state,
                          const double *inverse_constraint_rescaling,
                          const double *inverse_variable_rescaling)
{
    const cu_sparse_matrix_csr_t *A = state->constraint_matrix;
    // grid-stride: nnz * matrix_columns may exceed the int range
    const int blocks = batch_num_blocks((long long)A->num_nonzeros * state->matrix_columns);
    const int grid = blocks < MAX_SCALE_BLOCKS ? blocks : MAX_SCALE_BLOCKS;
    scale_csr_nnz_kernel<<<grid, THREADS_PER_BLOCK, 0, state->stream>>>(A->row_ind,
                                                                        A->col_ind,
                                                                        A->val,
                                                                        state->matrix_columns,
                                                                        inverse_variable_rescaling,
                                                                        inverse_constraint_rescaling,
                                                                        A->num_nonzeros);
}

static void ruiz_rescaling(batch_pdhg_solver_state_t *state,
                           int num_iterations,
                           rescale_info_t *rescale_info,
                           double *constraint_rescaling,
                           double *variable_rescaling,
                           double *inverse_constraint_rescaling,
                           double *inverse_variable_rescaling)
{
    const cu_sparse_matrix_csr_t *A = state->constraint_matrix, *AT = state->constraint_matrix_t;
    const int columns = state->matrix_columns;
    const int constraint_entries = state->num_constraints * columns;
    const int variable_entries = state->num_variables * columns;

    for (int iter = 0; iter < num_iterations; ++iter)
    {
        compute_csr_row_absmax_kernel<<<batch_num_blocks(constraint_entries), THREADS_PER_BLOCK, 0, state->stream>>>(
            A->row_ptr, A->val, A->value_map, columns, state->num_constraints, constraint_rescaling);
        clamp_sqrt_and_accum_kernel<<<batch_num_blocks(constraint_entries), THREADS_PER_BLOCK, 0, state->stream>>>(
            constraint_rescaling, inverse_constraint_rescaling, rescale_info->con_rescale, constraint_entries);

        compute_csr_row_absmax_kernel<<<batch_num_blocks(variable_entries), THREADS_PER_BLOCK, 0, state->stream>>>(
            AT->row_ptr, AT->val, AT->value_map, columns, state->num_variables, variable_rescaling);
        clamp_sqrt_and_accum_kernel<<<batch_num_blocks(variable_entries), THREADS_PER_BLOCK, 0, state->stream>>>(
            variable_rescaling, inverse_variable_rescaling, rescale_info->var_rescale, variable_entries);

        scale_problem(state, inverse_constraint_rescaling, inverse_variable_rescaling);
    }
}

static int log2_vector_width(long long num_nonzeros, int num_rows, int longest_row)
{
    if (longest_row >= 512)
        return MAX_LOG2_VECTOR_WIDTH;
    if (num_rows <= 0)
        return 0;
    const long long mean_nnz = (num_nonzeros + num_rows - 1) / num_rows;
    int log2_width = 0;
    while (log2_width < MAX_LOG2_VECTOR_WIDTH && (1LL << log2_width) < mean_nnz)
        ++log2_width;
    return log2_width;
}

static void longest_csr_rows(const batch_pdhg_solver_state_t *state, int *longest)
{
    int *device_longest = NULL;
    CUDA_CHECK(cudaMalloc(&device_longest, 2 * sizeof(int)));
    CUDA_CHECK(cudaMemset(device_longest, 0, 2 * sizeof(int)));

    max_csr_row_length_kernel<<<state->num_blocks_dual, THREADS_PER_BLOCK, 0, state->stream>>>(
        state->constraint_matrix->row_ptr, state->num_constraints, device_longest);
    max_csr_row_length_kernel<<<state->num_blocks_primal, THREADS_PER_BLOCK, 0, state->stream>>>(
        state->constraint_matrix_t->row_ptr, state->num_variables, device_longest + 1);

    CUDA_CHECK(cudaMemcpy(longest, device_longest, 2 * sizeof(int), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(device_longest));
}

// Geometric-mean scaling: each row/column is divided by sqrt(min * max) of the
// absolute values of its nonzeros, alternating between rows and columns.
// Reference: J.A. Tomlin, "On Scaling Linear Programming Problems,"
// Mathematical Programming Study 4 (1975) 146-166.
static void geometric_mean_rescaling(batch_pdhg_solver_state_t *state,
                                     int num_iterations,
                                     rescale_info_t *rescale_info,
                                     double *constraint_rescaling,
                                     double *variable_rescaling,
                                     double *inverse_constraint_rescaling,
                                     double *inverse_variable_rescaling)
{
    const cu_sparse_matrix_csr_t *A = state->constraint_matrix, *AT = state->constraint_matrix_t;
    const int columns = state->matrix_columns;
    const int num_constraints = state->num_constraints;
    const int num_variables = state->num_variables;
    const int constraint_entries = num_constraints * columns;
    const int variable_entries = num_variables * columns;

    fill_ones_kernel<<<batch_num_blocks(constraint_entries), THREADS_PER_BLOCK, 0, state->stream>>>(
        inverse_constraint_rescaling, constraint_entries);
    fill_ones_kernel<<<batch_num_blocks(variable_entries), THREADS_PER_BLOCK, 0, state->stream>>>(
        inverse_variable_rescaling, variable_entries);

    int longest[2] = {0, 0};
    longest_csr_rows(state, longest);
    const long long num_nonzeros = A->num_nonzeros;
    const int row_log2 = log2_vector_width(num_nonzeros, num_constraints, longest[0]);
    const int col_log2 = log2_vector_width(num_nonzeros, num_variables, longest[1]);
    const int row_blocks = batch_num_blocks((long long)constraint_entries << row_log2);
    const int col_blocks = batch_num_blocks((long long)variable_entries << col_log2);

    for (int iter = 0; iter < num_iterations; ++iter)
    {
        geometric_mean_iteration_kernel<<<row_blocks, THREADS_PER_BLOCK, 0, state->stream>>>(
            A->row_ptr,
            A->col_ind,
            A->val,
            A->value_map,
            columns,
            num_constraints,
            row_log2,
            inverse_variable_rescaling,
            inverse_constraint_rescaling);
        geometric_mean_iteration_kernel<<<col_blocks, THREADS_PER_BLOCK, 0, state->stream>>>(
            AT->row_ptr,
            AT->col_ind,
            AT->val,
            AT->value_map,
            columns,
            num_variables,
            col_log2,
            inverse_constraint_rescaling,
            inverse_variable_rescaling);
    }

    geometric_mean_finalize_kernel<<<batch_num_blocks(constraint_entries), THREADS_PER_BLOCK, 0, state->stream>>>(
        inverse_constraint_rescaling, constraint_rescaling, rescale_info->con_rescale, constraint_entries);
    geometric_mean_finalize_kernel<<<batch_num_blocks(variable_entries), THREADS_PER_BLOCK, 0, state->stream>>>(
        inverse_variable_rescaling, variable_rescaling, rescale_info->var_rescale, variable_entries);

    scale_problem(state, inverse_constraint_rescaling, inverse_variable_rescaling);
}

static void pock_chambolle_rescaling(batch_pdhg_solver_state_t *state,
                                     const double alpha,
                                     rescale_info_t *rescale_info,
                                     double *constraint_rescaling,
                                     double *variable_rescaling,
                                     double *inverse_constraint_rescaling,
                                     double *inverse_variable_rescaling)
{
    const cu_sparse_matrix_csr_t *A = state->constraint_matrix, *AT = state->constraint_matrix_t;
    const int columns = state->matrix_columns;
    const int constraint_entries = state->num_constraints * columns;
    const int variable_entries = state->num_variables * columns;

    compute_csr_row_powsum_kernel<<<batch_num_blocks(constraint_entries), THREADS_PER_BLOCK, 0, state->stream>>>(
        A->row_ptr, A->val, A->value_map, columns, state->num_constraints, alpha, constraint_rescaling);
    clamp_sqrt_and_accum_kernel<<<batch_num_blocks(constraint_entries), THREADS_PER_BLOCK, 0, state->stream>>>(
        constraint_rescaling, inverse_constraint_rescaling, rescale_info->con_rescale, constraint_entries);

    compute_csr_row_powsum_kernel<<<batch_num_blocks(variable_entries), THREADS_PER_BLOCK, 0, state->stream>>>(
        AT->row_ptr, AT->val, AT->value_map, columns, state->num_variables, 2.0 - alpha, variable_rescaling);
    clamp_sqrt_and_accum_kernel<<<batch_num_blocks(variable_entries), THREADS_PER_BLOCK, 0, state->stream>>>(
        variable_rescaling, inverse_variable_rescaling, rescale_info->var_rescale, variable_entries);

    scale_problem(state, inverse_constraint_rescaling, inverse_variable_rescaling);
}

// The cumulative scaling applied to the vectors, one pass each.
// values (num_rows x columns) times the factors of their rows, or divided by them (inverse)
static void scale_rows(
    batch_pdhg_solver_state_t *state, double *values, int num_rows, int columns, const double *rescaling, bool inverse)
{
    scale_rows_kernel<<<batch_num_blocks((long long)num_rows * columns), THREADS_PER_BLOCK, 0, state->stream>>>(
        values, num_rows, columns, rescaling, state->matrix_columns, inverse);
}

static void scale_vectors(batch_pdhg_solver_state_t *state, const rescale_info_t *rescale_info)
{
    const int n = state->num_variables, m = state->num_constraints, batch_size = state->batch_size;
    const double *variable_rescaling = rescale_info->var_rescale;
    const double *constraint_rescaling = rescale_info->con_rescale;

    scale_rows(state, state->objective_vector, n, state->objective_columns, variable_rescaling, true);
    scale_rows(state, state->variable_lower_bound, n, state->variable_bound_columns, variable_rescaling, false);
    scale_rows(state, state->variable_upper_bound, n, state->variable_bound_columns, variable_rescaling, false);
    scale_rows(state, state->initial_primal_solution, n, batch_size, variable_rescaling, false);

    scale_rows(state, state->constraint_lower_bound, m, state->constraint_bound_columns, constraint_rescaling, true);
    scale_rows(state, state->constraint_upper_bound, m, state->constraint_bound_columns, constraint_rescaling, true);
    scale_rows(state, state->initial_dual_solution, m, batch_size, constraint_rescaling, false);
}

static void copy_instance_scales_to_device(batch_pdhg_solver_state_t *state, const rescale_info_t *rescale_info)
{
    const size_t bytes = state->batch_size * sizeof(double);
    CUDA_CHECK(cudaMemcpy(
        state->d_constraint_bound_rescaling, rescale_info->con_bound_rescale, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(
        cudaMemcpy(state->d_objective_vector_rescaling, rescale_info->obj_vec_rescale, bytes, cudaMemcpyHostToDevice));
}

// One pair of scales per instance, 1 / (||bounds_b|| + 1) and 1 / (||c_b|| + 1). The kernels apply
// them where they read the data; here they scale only the starting point.
static void bound_objective_rescaling(batch_pdhg_solver_state_t *state, rescale_info_t *rescale_info)
{
    const int num_constraints = state->num_constraints;
    const int num_variables = state->num_variables;
    const int batch_size = state->batch_size;
    const int constraint_bound_columns = state->constraint_bound_columns, objective_columns = state->objective_columns;
    const int bound_entries = num_constraints * constraint_bound_columns,
              objective_entries = num_variables * objective_columns;

    // layout_buffer is free during the setup
    double *contrib_d = state->layout_buffer;
    compute_bound_contrib_kernel<<<batch_num_blocks(bound_entries), THREADS_PER_BLOCK, 0, state->stream>>>(
        state->constraint_lower_bound, state->constraint_upper_bound, bound_entries, contrib_d);
    batch_column_sums(state, contrib_d, num_constraints, constraint_bound_columns, state->reduce_result);

    compute_square_kernel<<<batch_num_blocks(objective_entries), THREADS_PER_BLOCK, 0, state->stream>>>(
        state->objective_vector, objective_entries, contrib_d);
    batch_column_sums(state, contrib_d, num_variables, objective_columns, state->reduce_result + batch_size);

    CUDA_CHECK(cudaMemcpy(
        state->reduce_result_h, state->reduce_result, 2 * batch_size * sizeof(double), cudaMemcpyDeviceToHost));
    for (int b = 0; b < batch_size; ++b)
    {
        double bnd_norm = sqrt(state->reduce_result_h[batch_column(constraint_bound_columns, b)]);
        double obj_norm = sqrt(state->reduce_result_h[batch_size + batch_column(objective_columns, b)]);
        rescale_info->con_bound_rescale[b] = 1.0 / (bnd_norm + 1.0);
        rescale_info->obj_vec_rescale[b] = 1.0 / (obj_norm + 1.0);
    }
    copy_instance_scales_to_device(state, rescale_info);

    scale_by_instance_kernel<<<state->num_blocks_primal_batch, THREADS_PER_BLOCK, 0, state->stream>>>(
        state->initial_primal_solution, num_variables, batch_size, state->d_constraint_bound_rescaling);
    scale_by_instance_kernel<<<state->num_blocks_dual_batch, THREADS_PER_BLOCK, 0, state->stream>>>(
        state->initial_dual_solution, num_constraints, batch_size, state->d_objective_vector_rescaling);
}

rescale_info_t *batch_rescale_problem(const batch_pdhg_parameters_t *params, batch_pdhg_solver_state_t *state)
{
    if (params->verbose)
    {
        printf("\nPreconditioning\n");
    }

    const int batch_size = state->batch_size;
    const int constraint_entries = state->num_constraints * state->matrix_columns;
    const int variable_entries = state->num_variables * state->matrix_columns;

    double start_rescaling = batch_wall_time();
    rescale_info_t *rescale_info = (rescale_info_t *)safe_calloc(1, sizeof(rescale_info_t));
    CUDA_CHECK(cudaMalloc(&rescale_info->con_rescale, constraint_entries * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&rescale_info->var_rescale, variable_entries * sizeof(double)));
    rescale_info->con_bound_rescale = (double *)safe_malloc(batch_size * sizeof(double));
    rescale_info->obj_vec_rescale = (double *)safe_malloc(batch_size * sizeof(double));
    fill_ones_kernel<<<batch_num_blocks(constraint_entries), THREADS_PER_BLOCK, 0, state->stream>>>(
        rescale_info->con_rescale, constraint_entries);
    fill_ones_kernel<<<batch_num_blocks(variable_entries), THREADS_PER_BLOCK, 0, state->stream>>>(
        rescale_info->var_rescale, variable_entries);

    double *constraint_rescaling = NULL, *variable_rescaling = NULL, *inverse_constraint_rescaling = NULL,
           *inverse_variable_rescaling = NULL;
    CUDA_CHECK(cudaMalloc(&constraint_rescaling, constraint_entries * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&variable_rescaling, variable_entries * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&inverse_constraint_rescaling, constraint_entries * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&inverse_variable_rescaling, variable_entries * sizeof(double)));

    if (params->geometric_mean_iterations > 0)
    {
        if (params->verbose)
        {
            printf("  Geometric-mean scaling (%d iterations)\n", params->geometric_mean_iterations);
        }
        geometric_mean_rescaling(state,
                                 params->geometric_mean_iterations,
                                 rescale_info,
                                 constraint_rescaling,
                                 variable_rescaling,
                                 inverse_constraint_rescaling,
                                 inverse_variable_rescaling);
    }
    if (params->l_inf_ruiz_iterations > 0)
    {
        if (params->verbose)
        {
            printf("  Ruiz scaling (%d iterations)\n", params->l_inf_ruiz_iterations);
        }
        ruiz_rescaling(state,
                       params->l_inf_ruiz_iterations,
                       rescale_info,
                       constraint_rescaling,
                       variable_rescaling,
                       inverse_constraint_rescaling,
                       inverse_variable_rescaling);
    }
    if (params->has_pock_chambolle_alpha)
    {
        if (params->verbose)
        {
            printf("  Pock-Chambolle scaling (alpha=%.4f)\n", params->pock_chambolle_alpha);
        }
        pock_chambolle_rescaling(state,
                                 params->pock_chambolle_alpha,
                                 rescale_info,
                                 constraint_rescaling,
                                 variable_rescaling,
                                 inverse_constraint_rescaling,
                                 inverse_variable_rescaling);
    }

    scale_vectors(state, rescale_info);

    for (int b = 0; b < batch_size; ++b)
    {
        rescale_info->con_bound_rescale[b] = 1.0;
        rescale_info->obj_vec_rescale[b] = 1.0;
    }
    if (params->bound_objective_rescaling)
    {
        if (params->verbose)
        {
            printf("  Bound-objective scaling (per instance)\n");
        }
        bound_objective_rescaling(state, rescale_info);
    }
    else
    {
        copy_instance_scales_to_device(state, rescale_info);
    }
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaStreamSynchronize(state->stream));

    rescale_info->rescaling_time_sec = batch_wall_time() - start_rescaling;

    CUDA_CHECK(cudaFree(constraint_rescaling));
    CUDA_CHECK(cudaFree(variable_rescaling));
    CUDA_CHECK(cudaFree(inverse_constraint_rescaling));
    CUDA_CHECK(cudaFree(inverse_variable_rescaling));

    return rescale_info;
}

void batch_rescale_info_free(rescale_info_t *info)
{
    if (info == NULL)
    {
        return;
    }
    if (info->con_rescale)
        CUDA_CHECK(cudaFree(info->con_rescale));
    if (info->var_rescale)
        CUDA_CHECK(cudaFree(info->var_rescale));
    free(info->con_bound_rescale);
    free(info->obj_vec_rescale);
    free(info);
}

// values times the factor of its row, or divided by it (cuPDLPx scale_variables_kernel)
__global__ void scale_rows_kernel(double *__restrict__ values,
                                  int num_rows,
                                  int columns,
                                  const double *__restrict__ rescaling,
                                  int rescaling_columns,
                                  bool inverse)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= num_rows * columns)
        return;
    int row = i / columns;
    double d = batch_value_at(rescaling, rescaling_columns, row, i - row * columns);
    values[i] *= inverse ? 1.0 / d : d;
}

__global__ void scale_csr_nnz_kernel(const int *__restrict__ constraint_row_ind,
                                     const int *__restrict__ constraint_col_ind,
                                     double *__restrict__ constraint_matrix_val,
                                     int columns,
                                     const double *__restrict__ inverse_variable_rescaling,
                                     const double *__restrict__ inverse_constraint_rescaling,
                                     int nnz)
{
    const long long total = (long long)nnz * columns;
    const long long stride = (long long)gridDim.x * blockDim.x;
    for (long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x; t < total; t += stride)
    {
        int k = (int)(t / columns);
        int v = (int)(t - (long long)k * columns);
        int i = constraint_row_ind[k];
        int j = constraint_col_ind[k];
        double scale = inverse_variable_rescaling[j * columns + v] * inverse_constraint_rescaling[i * columns + v];
        constraint_matrix_val[t] *= scale;
    }
}

__global__ void compute_csr_row_absmax_kernel(const int *__restrict__ row_ptr,
                                              const double *__restrict__ matrix_vals,
                                              const int *__restrict__ value_map,
                                              int columns,
                                              int num_rows,
                                              double *__restrict__ row_absmax_values)
{
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= num_rows * columns)
        return;
    int i = t / columns;
    int v = t - i * columns;
    int s = row_ptr[i], e = row_ptr[i + 1];
    double m = 0.0;
    for (int k = s; k < e; ++k)
    {
        double val = fabs(batch_matrix_value(matrix_vals, value_map, columns, k, v));
        if (!isfinite(val))
            val = 0.0;
        if (val > m)
            m = val;
    }
    row_absmax_values[t] = m;
}

static __device__ __forceinline__ double pow_fast(double v, double p)
{
    if (p == 2.0)
        return v * v;
    if (p == 1.0)
        return v;
    if (p == 0.5)
        return sqrt(v);
    return pow(v, p);
}

__global__ void compute_csr_row_powsum_kernel(const int *__restrict__ row_ptr,
                                              const double *__restrict__ matrix_vals,
                                              const int *__restrict__ value_map,
                                              int columns,
                                              int num_rows,
                                              double degree,
                                              double *__restrict__ row_powsum_values)
{
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= num_rows * columns)
        return;
    int i = t / columns;
    int v = t - i * columns;
    int s = row_ptr[i], e = row_ptr[i + 1];
    double acc = 0.0;
    for (int k = s; k < e; ++k)
    {
        double val = fabs(batch_matrix_value(matrix_vals, value_map, columns, k, v));
        if (!isfinite(val))
            val = 0.0;
        acc += pow_fast(val, degree);
    }
    row_powsum_values[t] = acc;
}

__global__ void clamp_sqrt_and_accum_kernel(double *__restrict__ scaling_factors,
                                            double *__restrict__ inverse_scaling_factors,
                                            double *__restrict__ cumulative_rescaling,
                                            int num_variables)
{
    for (int t = blockIdx.x * blockDim.x + threadIdx.x; t < num_variables; t += blockDim.x * gridDim.x)
    {
        double v = scaling_factors[t];
        double s = (v < SCALING_EPSILON) ? 1.0 : sqrt(v);
        cumulative_rescaling[t] *= s;
        scaling_factors[t] = s;
        inverse_scaling_factors[t] = 1.0 / s;
    }
}

__global__ void compute_bound_contrib_kernel(const double *__restrict__ constraint_lower_bound,
                                             const double *__restrict__ constraint_upper_bound,
                                             int num_constraints,
                                             double *__restrict__ contrib)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= num_constraints)
        return;

    double Li = constraint_lower_bound[i];
    double Ui = constraint_upper_bound[i];
    bool fL = isfinite(Li);
    bool fU = isfinite(Ui);

    double acc = 0.0;

    // follow the existing semantics
    if (fL && (!fU || fabs(Li - Ui) > SCALING_EPSILON))
        acc += Li * Li;
    if (fU)
        acc += Ui * Ui;

    contrib[i] = acc;
}

__global__ void compute_square_kernel(const double *__restrict__ x, int n, double *__restrict__ squares)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        squares[i] = x[i] * x[i];
}

__global__ void scale_by_instance_kernel(double *__restrict__ x,
                                         int num_rows,
                                         int batch_size,
                                         const double *__restrict__ instance_scale)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < num_rows * batch_size)
        x[i] *= instance_scale[i % batch_size];
}

__global__ void fill_ones_kernel(double *__restrict__ x, int num_variables)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < num_variables)
        x[i] = 1.0;
}

__global__ void max_csr_row_length_kernel(const int *__restrict__ row_ptr, int num_rows, int *__restrict__ result)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < num_rows)
        atomicMax(result, row_ptr[i + 1] - row_ptr[i]);
}

__global__ void geometric_mean_iteration_kernel(const int *__restrict__ row_ptr,
                                                const int *__restrict__ col_ind,
                                                const double *__restrict__ matrix_vals,
                                                const int *__restrict__ value_map,
                                                int columns,
                                                int num_rows,
                                                int log2_width,
                                                const double *__restrict__ other_multiplier,
                                                double *__restrict__ multiplier)
{
    const int width = 1 << log2_width;
    const int groups_per_block = blockDim.x >> log2_width;
    const int entry = blockIdx.x * groups_per_block + (threadIdx.x >> log2_width);
    const int lane = threadIdx.x & (width - 1);

    double lo = INFINITY, hi = 0.0;
    if (entry < num_rows * columns)
    {
        const int row = entry / columns;
        const int v = entry - row * columns;
        const int start = row_ptr[row], end = row_ptr[row + 1];
        for (int k = start + lane; k < end; k += width)
        {
            const double scaled = fabs(batch_matrix_value(matrix_vals, value_map, columns, k, v)) *
                other_multiplier[col_ind[k] * columns + v];
            if (!(scaled > 0.0 && isfinite(scaled)))
                continue;
            lo = fmin(lo, scaled);
            hi = fmax(hi, scaled);
        }
    }

    for (int offset = width >> 1; offset > 0; offset >>= 1)
    {
        lo = fmin(lo, __shfl_down_sync(0xffffffffu, lo, offset, width));
        hi = fmax(hi, __shfl_down_sync(0xffffffffu, hi, offset, width));
    }

    if (lane != 0 || entry >= num_rows * columns || hi <= 0.0)
        return;

    const double updated = 1.0 / (sqrt(lo) * sqrt(hi));
    multiplier[entry] = fmin(fmax(updated, 1.0 / GEOMETRIC_MEAN_MULTIPLIER_MAX), GEOMETRIC_MEAN_MULTIPLIER_MAX);
}

__global__ void geometric_mean_finalize_kernel(const double *__restrict__ multiplier,
                                               double *__restrict__ scaling_factors,
                                               double *__restrict__ cumulative_rescaling,
                                               int n)
{
    for (int t = blockIdx.x * blockDim.x + threadIdx.x; t < n; t += blockDim.x * gridDim.x)
    {
        const double divisor = 1.0 / multiplier[t];
        cumulative_rescaling[t] *= divisor;
        scaling_factors[t] = divisor;
    }
}
