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

// Modified from cuPDLPx src/termination.cu; every reduction returns one value per instance.

#include "batch_pdhg.h"
#include "reduce.h"
#include "termination.h"
#include "utils.h"

#include <math.h>

__global__ void compute_delta_dual_solution_kernel(const double *__restrict__ from_dual,
                                                   const double *__restrict__ to_dual,
                                                   double *__restrict__ delta_dual,
                                                   int n_cons)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n_cons)
    {
        delta_dual[i] = (to_dual[i] - from_dual[i]);
    }
}

// primal residual and primal slack; rows from SCALAR_PRIMAL_RES_SQ
__global__ void compute_constraint_residual_kernel(const double *__restrict__ primal_product,
                                                   const double *__restrict__ pdhg_dual,
                                                   batch_constraint_data_t cons,
                                                   const double *__restrict__ constraint_rescaling,
                                                   int rescaling_columns,
                                                   int num_constraints,
                                                   int batch_size,
                                                   double *__restrict__ partial)
{
    __shared__ double shared[REDUCE_BLOCK_Y][REDUCE_BLOCK_X];
    int b = blockIdx.x * REDUCE_BLOCK_X + threadIdx.x;
    double res_sq = 0.0, res_max = 0.0, slack_sum = 0.0;
    if (b < batch_size)
    {
        for (int row = blockIdx.y * REDUCE_BLOCK_Y + threadIdx.y; row < num_constraints;
             row += gridDim.y * REDUCE_BLOCK_Y)
        {
            int i = row * batch_size + b;
            double lower, upper;
            constraint_data_at(&cons, row, b, &lower, &upper);
            double clamped_val = fmax(lower, fmin(primal_product[i], upper));
            double r =
                (primal_product[i] - clamped_val) * batch_value_at(constraint_rescaling, rescaling_columns, row, b);
            res_sq += r * r;
            res_max = fmax(res_max, fabs(r));
            slack_sum +=
                fmax(pdhg_dual[i], 0.0) * finite_or_zero(lower) + fmin(pdhg_dual[i], 0.0) * finite_or_zero(upper);
        }
    }
    res_sq = block_reduce_rows_sum(res_sq, shared);
    res_max = block_reduce_rows_max(res_max, shared);
    slack_sum = block_reduce_rows_sum(slack_sum, shared);
    if (threadIdx.y == 0 && b < batch_size)
    {
        double *out = partial + blockIdx.y * 3 * batch_size + b;
        out[0 * batch_size] = res_sq;
        out[1 * batch_size] = res_max;
        out[2 * batch_size] = slack_sum;
    }
}

// dual residual, c^T x and dual_slack^T x; rows from SCALAR_DUAL_RES_SQ
__global__ void compute_variable_residual_kernel(const double *__restrict__ dual_product,
                                                 const double *__restrict__ dual_slack,
                                                 batch_variable_data_t vars,
                                                 const double *__restrict__ pdhg_primal,
                                                 const double *__restrict__ variable_rescaling,
                                                 int rescaling_columns,
                                                 int num_variables,
                                                 int batch_size,
                                                 double *__restrict__ partial)
{
    __shared__ double shared[REDUCE_BLOCK_Y][REDUCE_BLOCK_X];
    int b = blockIdx.x * REDUCE_BLOCK_X + threadIdx.x;
    double res_sq = 0.0, res_max = 0.0, objective_dot = 0.0, slack_dot = 0.0;
    if (b < batch_size)
    {
        for (int row = blockIdx.y * REDUCE_BLOCK_Y + threadIdx.y; row < num_variables;
             row += gridDim.y * REDUCE_BLOCK_Y)
        {
            int j = row * batch_size + b;
            double c = objective_at(&vars, row, b);
            double r =
                (c - dual_product[j] - dual_slack[j]) * batch_value_at(variable_rescaling, rescaling_columns, row, b);
            res_sq += r * r;
            res_max = fmax(res_max, fabs(r));
            objective_dot += c * pdhg_primal[j];
            slack_dot += dual_slack[j] * pdhg_primal[j];
        }
    }
    res_sq = block_reduce_rows_sum(res_sq, shared);
    res_max = block_reduce_rows_max(res_max, shared);
    objective_dot = block_reduce_rows_sum(objective_dot, shared);
    slack_dot = block_reduce_rows_sum(slack_dot, shared);
    if (threadIdx.y == 0 && b < batch_size)
    {
        double *out = partial + blockIdx.y * 4 * batch_size + b;
        out[0 * batch_size] = res_sq;
        out[1 * batch_size] = res_max;
        out[2 * batch_size] = objective_dot;
        out[3 * batch_size] = slack_dot;
    }
}

// row SCALAR_FIXED_POINT_DUAL_SQ
__global__ void compute_fixed_point_dual_kernel(const double *__restrict__ delta_dual,
                                                int num_constraints,
                                                int batch_size,
                                                double *__restrict__ partial)
{
    __shared__ double shared[REDUCE_BLOCK_Y][REDUCE_BLOCK_X];
    int b = blockIdx.x * REDUCE_BLOCK_X + threadIdx.x;
    double dual_sq = 0.0;
    if (b < batch_size)
    {
        for (int row = blockIdx.y * REDUCE_BLOCK_Y + threadIdx.y; row < num_constraints;
             row += gridDim.y * REDUCE_BLOCK_Y)
        {
            double d = delta_dual[row * batch_size + b];
            dual_sq += d * d;
        }
    }
    dual_sq = block_reduce_rows_sum(dual_sq, shared);
    if (threadIdx.y == 0 && b < batch_size)
    {
        partial[blockIdx.y * batch_size + b] = dual_sq;
    }
}

// rows SCALAR_FIXED_POINT_PRIMAL_SQ and SCALAR_FIXED_POINT_CROSS
__global__ void compute_fixed_point_primal_kernel(const double *__restrict__ from_primal,
                                                  const double *__restrict__ to_primal,
                                                  const double *__restrict__ delta_dual_product,
                                                  int num_variables,
                                                  int batch_size,
                                                  double *__restrict__ partial)
{
    __shared__ double shared[REDUCE_BLOCK_Y][REDUCE_BLOCK_X];
    int b = blockIdx.x * REDUCE_BLOCK_X + threadIdx.x;
    double primal_sq = 0.0, cross = 0.0;
    if (b < batch_size)
    {
        for (int row = blockIdx.y * REDUCE_BLOCK_Y + threadIdx.y; row < num_variables;
             row += gridDim.y * REDUCE_BLOCK_Y)
        {
            int j = row * batch_size + b;
            double d = to_primal[j] - from_primal[j];
            primal_sq += d * d;
            cross += delta_dual_product[j] * d;
        }
    }
    primal_sq = block_reduce_rows_sum(primal_sq, shared);
    cross = block_reduce_rows_sum(cross, shared);
    if (threadIdx.y == 0 && b < batch_size)
    {
        double *out = partial + blockIdx.y * 2 * batch_size + b;
        out[0 * batch_size] = primal_sq;
        out[1 * batch_size] = cross;
    }
}

__global__ void compute_restart_distance_kernel(const double *__restrict__ from,
                                                const double *__restrict__ to,
                                                int num_rows,
                                                int batch_size,
                                                double *__restrict__ partial)
{
    __shared__ double shared[REDUCE_BLOCK_Y][REDUCE_BLOCK_X];
    int b = blockIdx.x * REDUCE_BLOCK_X + threadIdx.x;
    double dist_sq = 0.0;
    if (b < batch_size)
    {
        for (int row = blockIdx.y * REDUCE_BLOCK_Y + threadIdx.y; row < num_rows; row += gridDim.y * REDUCE_BLOCK_Y)
        {
            double d = to[row * batch_size + b] - from[row * batch_size + b];
            dist_sq += d * d;
        }
    }
    dist_sq = block_reduce_rows_sum(dist_sq, shared);
    if (threadIdx.y == 0 && b < batch_size)
    {
        partial[blockIdx.y * batch_size + b] = dist_sq;
    }
}

static double *scalar_row(const batch_pdhg_solver_state_t *state, double *scalars, device_scalar_t q)
{
    return scalars + (size_t)q * state->batch_size;
}

void batch_fetch_device_scalars(batch_pdhg_solver_state_t *state)
{
    // the infeasibility rows only while batch_optimize detects infeasibility
    const int num_rows = state->detect_infeasibility ? NUM_ALL_SCALARS : NUM_DEVICE_SCALARS;
    CUDA_CHECK(cudaMemcpyAsync(state->scalars_h,
                               state->scalars_d,
                               (size_t)num_rows * state->batch_size * sizeof(double),
                               cudaMemcpyDeviceToHost,
                               state->stream));
    CUDA_CHECK(cudaStreamSynchronize(state->stream));
}

void batch_compute_residual_device(batch_pdhg_solver_state_t *state)
{
    const int batch_size = state->batch_size;
    batch_spmm_Ax(state->sparse_handle, state->spmm_ctx, state->pdhg_primal_solution, state->primal_product);
    batch_spmm_ATx(state->sparse_handle, state->spmm_ctx, state->pdhg_dual_solution, state->dual_product);

    dim3 block(REDUCE_BLOCK_X, REDUCE_BLOCK_Y);
    int groups = batch_reduce_groups(state->num_constraints);
    dim3 grid((batch_size + REDUCE_BLOCK_X - 1) / REDUCE_BLOCK_X, groups);
    compute_constraint_residual_kernel<<<grid, block, 0, state->stream>>>(state->primal_product,
                                                                          state->pdhg_dual_solution,
                                                                          batch_constraint_data(state),
                                                                          state->constraint_rescaling,
                                                                          state->matrix_columns,
                                                                          state->num_constraints,
                                                                          batch_size,
                                                                          state->reduce_partial);
    batch_sum_partials(state, groups, 3, 1u << 1, scalar_row(state, state->scalars_d, SCALAR_PRIMAL_RES_SQ));

    groups = batch_reduce_groups(state->num_variables);
    grid.y = groups;
    compute_variable_residual_kernel<<<grid, block, 0, state->stream>>>(state->dual_product,
                                                                        state->dual_slack,
                                                                        batch_variable_data(state),
                                                                        state->pdhg_primal_solution,
                                                                        state->variable_rescaling,
                                                                        state->matrix_columns,
                                                                        state->num_variables,
                                                                        batch_size,
                                                                        state->reduce_partial);
    batch_sum_partials(state, groups, 4, 1u << 1, scalar_row(state, state->scalars_d, SCALAR_DUAL_RES_SQ));
}

void batch_compute_residual_host(batch_pdhg_solver_state_t *state, batch_norm_type_t optimality_norm)
{
    const double *primal_res_sq = scalar_row(state, state->scalars_h, SCALAR_PRIMAL_RES_SQ);
    const double *primal_res_max = scalar_row(state, state->scalars_h, SCALAR_PRIMAL_RES_MAX);
    const double *primal_slack_sum = scalar_row(state, state->scalars_h, SCALAR_PRIMAL_SLACK_SUM);
    const double *dual_res_sq = scalar_row(state, state->scalars_h, SCALAR_DUAL_RES_SQ);
    const double *dual_res_max = scalar_row(state, state->scalars_h, SCALAR_DUAL_RES_MAX);
    const double *objective_dot = scalar_row(state, state->scalars_h, SCALAR_OBJECTIVE_DOT);
    const double *dual_slack_dot = scalar_row(state, state->scalars_h, SCALAR_DUAL_SLACK_DOT);
    bool linf = optimality_norm == BATCH_NORM_TYPE_L_INF;

    for (int b = 0; b < state->batch_size; ++b)
    {
        state->absolute_primal_residual[b] =
            (linf ? primal_res_max[b] : sqrt(primal_res_sq[b])) / state->constraint_bound_rescaling[b];
        state->absolute_dual_residual[b] =
            (linf ? dual_res_max[b] : sqrt(dual_res_sq[b])) / state->objective_vector_rescaling[b];

        double scale = state->constraint_bound_rescaling[b] * state->objective_vector_rescaling[b];
        state->primal_objective_value[b] = objective_dot[b] / scale;
        state->dual_objective_value[b] = (dual_slack_dot[b] + primal_slack_sum[b]) / scale;

        state->relative_primal_residual[b] =
            state->absolute_primal_residual[b] / (1.0 + state->constraint_bound_norm[b]);
        state->relative_dual_residual[b] = state->absolute_dual_residual[b] / (1.0 + state->objective_vector_norm[b]);
        state->objective_gap[b] = fabs(state->primal_objective_value[b] - state->dual_objective_value[b]);
        state->relative_objective_gap[b] = state->objective_gap[b] /
            (1.0 + fabs(state->primal_objective_value[b]) + fabs(state->dual_objective_value[b]));
    }
}

void batch_compute_fixed_point_error_device(batch_pdhg_solver_state_t *state)
{
    const int batch_size = state->batch_size;
    compute_delta_dual_solution_kernel<<<state->num_blocks_dual_batch, THREADS_PER_BLOCK, 0, state->stream>>>(
        state->pdhg_dual_solution,
        state->reflected_dual_solution,
        state->delta_dual_solution,
        state->num_constraints * batch_size);

    batch_spmm_ATx(state->sparse_handle, state->spmm_ctx, state->delta_dual_solution, state->delta_dual_product);

    dim3 block(REDUCE_BLOCK_X, REDUCE_BLOCK_Y);
    int groups = batch_reduce_groups(state->num_constraints);
    dim3 grid((batch_size + REDUCE_BLOCK_X - 1) / REDUCE_BLOCK_X, groups);
    compute_fixed_point_dual_kernel<<<grid, block, 0, state->stream>>>(
        state->delta_dual_solution, state->num_constraints, batch_size, state->reduce_partial);
    batch_sum_partials(state, groups, 1, 0u, scalar_row(state, state->scalars_d, SCALAR_FIXED_POINT_DUAL_SQ));

    groups = batch_reduce_groups(state->num_variables);
    grid.y = groups;
    compute_fixed_point_primal_kernel<<<grid, block, 0, state->stream>>>(state->pdhg_primal_solution,
                                                                         state->reflected_primal_solution,
                                                                         state->delta_dual_product,
                                                                         state->num_variables,
                                                                         batch_size,
                                                                         state->reduce_partial);
    batch_sum_partials(state, groups, 2, 0u, scalar_row(state, state->scalars_d, SCALAR_FIXED_POINT_PRIMAL_SQ));
}

void batch_compute_fixed_point_error_host(batch_pdhg_solver_state_t *state)
{
    const double *dual_sq = scalar_row(state, state->scalars_h, SCALAR_FIXED_POINT_DUAL_SQ);
    const double *primal_sq = scalar_row(state, state->scalars_h, SCALAR_FIXED_POINT_PRIMAL_SQ);
    const double *cross = scalar_row(state, state->scalars_h, SCALAR_FIXED_POINT_CROSS);
    for (int b = 0; b < state->batch_size; ++b)
    {
        // measure in the M-norm of the global step (no active-set boost here)
        double norm_step = fmin(state->step_size[b], state->base_step_size[b]);
        double movement = primal_sq[b] * state->primal_weight[b] + dual_sq[b] / state->primal_weight[b];
        double interaction = 2.0 * norm_step * cross[b];
        state->fixed_point_error[b] = sqrt(movement + interaction);
    }
}

void batch_compute_fixed_point_error(batch_pdhg_solver_state_t *state)
{
    batch_compute_fixed_point_error_device(state);
    batch_fetch_device_scalars(state);
    batch_compute_fixed_point_error_host(state);
}

void batch_launch_restart_reductions(batch_pdhg_solver_state_t *state)
{
    const int batch_size = state->batch_size;
    dim3 block(REDUCE_BLOCK_X, REDUCE_BLOCK_Y);
    int groups = batch_reduce_groups(state->num_variables);
    dim3 grid((batch_size + REDUCE_BLOCK_X - 1) / REDUCE_BLOCK_X, groups);
    compute_restart_distance_kernel<<<grid, block, 0, state->stream>>>(state->initial_primal_solution,
                                                                       state->pdhg_primal_solution,
                                                                       state->num_variables,
                                                                       batch_size,
                                                                       state->reduce_partial);
    batch_sum_partials(state, groups, 1, 0u, scalar_row(state, state->scalars_d, SCALAR_RESTART_PRIMAL_SQ));

    groups = batch_reduce_groups(state->num_constraints);
    grid.y = groups;
    compute_restart_distance_kernel<<<grid, block, 0, state->stream>>>(state->initial_dual_solution,
                                                                       state->pdhg_dual_solution,
                                                                       state->num_constraints,
                                                                       batch_size,
                                                                       state->reduce_partial);
    batch_sum_partials(state, groups, 1, 0u, scalar_row(state, state->scalars_d, SCALAR_RESTART_DUAL_SQ));
}

static bool
optimality_criteria_met(const batch_pdhg_solver_state_t *state, int b, double rel_opt_tol, double rel_feas_tol)
{
    return state->relative_dual_residual[b] < rel_feas_tol && state->relative_primal_residual[b] < rel_feas_tol &&
        state->relative_objective_gap[b] < rel_opt_tol;
}

static bool primal_infeasibility_criteria_met(const batch_pdhg_solver_state_t *state, int b, double eps)
{
    return state->dual_ray_objective[b] > 0.0 && state->dual_ray_certificate_error[b] <= eps;
}

static bool dual_infeasibility_criteria_met(const batch_pdhg_solver_state_t *state, int b, double eps)
{
    return state->primal_ray_linear_objective[b] < 0.0 && state->primal_ray_certificate_error[b] <= eps;
}

static void terminate_instance(batch_pdhg_solver_state_t *state, int b, batch_termination_reason_t reason)
{
    state->termination_reason[b] = reason;
    state->iteration_count[b] = state->total_count;
    state->active[b] = 0;
}

// The caller updates state->cumulative_time_sec first.
void batch_check_termination_criteria(batch_pdhg_solver_state_t *state, const batch_termination_criteria_t *criteria)
{
    for (int b = 0; b < state->batch_size; ++b)
    {
        if (!state->active[b])
        {
            continue;
        }
        if (optimality_criteria_met(state, b, criteria->eps_optimal_relative, criteria->eps_feasible_relative))
        {
            terminate_instance(state, b, BATCH_TERMINATION_REASON_OPTIMAL);
            continue;
        }
        if (primal_infeasibility_criteria_met(state, b, criteria->eps_infeasible_relative))
        {
            terminate_instance(state, b, BATCH_TERMINATION_REASON_PRIMAL_INFEASIBLE);
            continue;
        }
        if (dual_infeasibility_criteria_met(state, b, criteria->eps_infeasible_relative))
        {
            terminate_instance(state, b, BATCH_TERMINATION_REASON_DUAL_INFEASIBLE);
            continue;
        }
        if (state->total_count >= criteria->iteration_limit)
        {
            terminate_instance(state, b, BATCH_TERMINATION_REASON_ITERATION_LIMIT);
            continue;
        }
        if (state->cumulative_time_sec >= criteria->time_sec_limit)
        {
            terminate_instance(state, b, BATCH_TERMINATION_REASON_TIME_LIMIT);
            continue;
        }
    }
}

void batch_compute_residual(batch_pdhg_solver_state_t *state, batch_residual_t *residual)
{
    CUDA_CHECK(cudaSetDevice(state->device));
    batch_compute_residual_device(state);
    batch_fetch_device_scalars(state);
    batch_compute_residual_host(state, state->optimality_norm);
    for (int b = 0; b < state->batch_size; ++b)
    {
        batch_residual_t *r = &residual[b];
        r->absolute_primal_residual = state->absolute_primal_residual[b];
        r->relative_primal_residual = state->relative_primal_residual[b];
        r->absolute_dual_residual = state->absolute_dual_residual[b];
        r->relative_dual_residual = state->relative_dual_residual[b];
        r->primal_objective_value = state->primal_objective_value[b];
        r->dual_objective_value = state->dual_objective_value[b];
        r->objective_gap = state->objective_gap[b];
        r->relative_objective_gap = state->relative_objective_gap[b];
    }
}
