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

// Modified from cuPDLPx src/solver.cu. The update kernels are those of cuPDLPx on the batch layout
// (instance b = i % batch_size); the *_fused_* kernels compute their row of A^T y or A x themselves.

#include "batch_pdhg.h"
#include "infeasibility.h"
#include "preconditioner.h"
#include "reduce.h"
#include "termination.h"
#include "utils.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

__global__ void build_row_ind(const int *__restrict__ row_ptr, int num_rows, int *__restrict__ row_ind);
__global__ void fill_positions_kernel(double *__restrict__ positions, int nnz);
__global__ void positions_to_map_kernel(const double *__restrict__ positions, int nnz, int *__restrict__ map);
__global__ void matrix_values_to_batch_layout_kernel(
    const double *__restrict__ chunk, int nnz, int first, int count, int batch_size, double *__restrict__ values);
__global__ void
gather_values_kernel(const double *__restrict__ values, const int *__restrict__ map, int nnz, double *__restrict__ out);
__global__ void compute_objective_norm_kernel(const double *__restrict__ objective,
                                              int num_variables,
                                              int columns,
                                              double *__restrict__ partial);
__global__ void compute_constraint_bound_norm_kernel(const double *__restrict__ constraint_lower,
                                                     const double *__restrict__ constraint_upper,
                                                     int num_constraints,
                                                     int columns,
                                                     double *__restrict__ partial);
__global__ void compute_next_primal_solution_kernel(double *__restrict__ current_primal,
                                                    double *__restrict__ reflected_primal,
                                                    const double *__restrict__ initial_primal,
                                                    const double *__restrict__ dual_product,
                                                    batch_variable_data_t vars,
                                                    int n,
                                                    int batch_size,
                                                    const unsigned char *__restrict__ d_active,
                                                    const double *__restrict__ d_step_size,
                                                    const int *__restrict__ d_base_count,
                                                    int k_offset,
                                                    double reflection_coeff);
__global__ void compute_next_primal_solution_major_kernel(double *__restrict__ current_primal,
                                                          double *__restrict__ pdhg_primal,
                                                          double *__restrict__ reflected_primal,
                                                          const double *__restrict__ initial_primal,
                                                          const double *__restrict__ dual_product,
                                                          batch_variable_data_t vars,
                                                          int n,
                                                          int batch_size,
                                                          const unsigned char *__restrict__ d_active,
                                                          const double *__restrict__ d_step_size,
                                                          double *__restrict__ dual_slack,
                                                          const int *__restrict__ d_base_count,
                                                          int k_offset,
                                                          double reflection_coeff);
__global__ void compute_next_dual_solution_kernel(double *__restrict__ current_dual,
                                                  const double *__restrict__ initial_dual,
                                                  const double *__restrict__ primal_product,
                                                  batch_constraint_data_t cons,
                                                  int n,
                                                  int batch_size,
                                                  const unsigned char *__restrict__ d_active,
                                                  const double *__restrict__ d_step_size,
                                                  const int *__restrict__ d_base_count,
                                                  int k_offset,
                                                  double reflection_coeff);
__global__ void compute_next_dual_solution_major_kernel(double *__restrict__ current_dual,
                                                        double *__restrict__ pdhg_dual,
                                                        double *__restrict__ reflected_dual,
                                                        const double *__restrict__ initial_dual,
                                                        const double *__restrict__ primal_product,
                                                        batch_constraint_data_t cons,
                                                        int n,
                                                        int batch_size,
                                                        const unsigned char *__restrict__ d_active,
                                                        const double *__restrict__ d_step_size,
                                                        const int *__restrict__ d_base_count,
                                                        int k_offset,
                                                        double reflection_coeff);
__global__ void compute_next_primal_solution_fused_kernel(double *__restrict__ current_primal,
                                                          double *__restrict__ reflected_primal,
                                                          const double *__restrict__ initial_primal,
                                                          const double *__restrict__ current_dual,
                                                          const int *__restrict__ AT_row_ptr,
                                                          const int *__restrict__ AT_col_ind,
                                                          const double *__restrict__ AT_val,
                                                          const int *__restrict__ AT_value_map,
                                                          int value_columns,
                                                          batch_variable_data_t vars,
                                                          int num_rows,
                                                          int batch_size,
                                                          const unsigned char *__restrict__ d_active,
                                                          const double *__restrict__ d_step_size,
                                                          const int *__restrict__ d_base_count,
                                                          int k_offset,
                                                          double reflection_coeff);
__global__ void compute_next_primal_solution_fused_major_kernel(double *__restrict__ current_primal,
                                                                double *__restrict__ pdhg_primal,
                                                                double *__restrict__ reflected_primal,
                                                                const double *__restrict__ initial_primal,
                                                                const double *__restrict__ current_dual,
                                                                const int *__restrict__ AT_row_ptr,
                                                                const int *__restrict__ AT_col_ind,
                                                                const double *__restrict__ AT_val,
                                                                const int *__restrict__ AT_value_map,
                                                                int value_columns,
                                                                batch_variable_data_t vars,
                                                                int num_rows,
                                                                int batch_size,
                                                                const unsigned char *__restrict__ d_active,
                                                                const double *__restrict__ d_step_size,
                                                                double *__restrict__ dual_slack,
                                                                const int *__restrict__ d_base_count,
                                                                int k_offset,
                                                                double reflection_coeff);
__global__ void compute_next_dual_solution_fused_kernel(double *__restrict__ current_dual,
                                                        const double *__restrict__ initial_dual,
                                                        const double *__restrict__ reflected_primal,
                                                        const int *__restrict__ A_row_ptr,
                                                        const int *__restrict__ A_col_ind,
                                                        const double *__restrict__ A_val,
                                                        const int *__restrict__ A_value_map,
                                                        int value_columns,
                                                        batch_constraint_data_t cons,
                                                        int num_rows,
                                                        int batch_size,
                                                        const unsigned char *__restrict__ d_active,
                                                        const double *__restrict__ d_step_size,
                                                        const int *__restrict__ d_base_count,
                                                        int k_offset,
                                                        double reflection_coeff);
__global__ void compute_next_dual_solution_fused_major_kernel(double *__restrict__ current_dual,
                                                              double *__restrict__ pdhg_dual,
                                                              double *__restrict__ reflected_dual,
                                                              const double *__restrict__ initial_dual,
                                                              const double *__restrict__ reflected_primal,
                                                              const int *__restrict__ A_row_ptr,
                                                              const int *__restrict__ A_col_ind,
                                                              const double *__restrict__ A_val,
                                                              const int *__restrict__ A_value_map,
                                                              int value_columns,
                                                              batch_constraint_data_t cons,
                                                              int num_rows,
                                                              int batch_size,
                                                              const unsigned char *__restrict__ d_active,
                                                              const double *__restrict__ d_step_size,
                                                              const int *__restrict__ d_base_count,
                                                              int k_offset,
                                                              double reflection_coeff);
__global__ void add_inner_count_kernel(int *__restrict__ d_inner_count, int batch_size, int count);
__global__ void perform_restart_kernel(double *__restrict__ current_solution,
                                       double *__restrict__ initial_solution,
                                       const double *__restrict__ pdhg_solution,
                                       const unsigned char *__restrict__ restart_mask,
                                       int n,
                                       int batch_size);
__global__ void reset_inner_count_kernel(int *__restrict__ d_inner_count,
                                         const unsigned char *__restrict__ restart_mask,
                                         int batch_size);
__global__ void rescale_solution_kernel(const double *__restrict__ solution,
                                        const double *__restrict__ row_rescaling,
                                        int rescaling_columns,
                                        const double *__restrict__ instance_rescaling,
                                        int num_rows,
                                        int batch_size,
                                        double *__restrict__ output);
__global__ void compute_and_rescale_reduced_cost_kernel(double *__restrict__ reduced_cost,
                                                        batch_variable_data_t vars,
                                                        const double *__restrict__ dual_product,
                                                        const double *__restrict__ variable_rescaling,
                                                        int rescaling_columns,
                                                        const double *__restrict__ objective_vector_rescaling,
                                                        int n_vars,
                                                        int batch_size);

static batch_result_t *create_result_from_state(batch_pdhg_solver_state_t *state);
static void perform_restart(batch_pdhg_solver_state_t *state, const batch_pdhg_parameters_t *params);
static void destroy_graph_exec(cudaGraphExec_t *graph_exec);

// The entry of this thread in a fused kernel. With at least BATCH_TILE instances a warp takes
// BATCH_TILE instances of one row, so that a tile reads a slice of the other vector that stays in L2.
#ifndef BATCH_TILE
#define BATCH_TILE 64
#endif
__device__ __forceinline__ bool batch_entry(int num_rows, int batch_size, int *row, int *b, int *i)
{
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (batch_size >= BATCH_TILE)
    {
        *row = t / BATCH_TILE;
        *b = blockIdx.y * BATCH_TILE + t % BATCH_TILE;
        if (*row >= num_rows || *b >= batch_size)
            return false;
    }
    else
    {
        if (t >= num_rows * batch_size)
            return false;
        *row = t / batch_size;
        *b = t - *row * batch_size;
    }
    *i = *row * batch_size + *b;
    return true;
}

static dim3 batch_grid(int num_rows, int batch_size)
{
    if (batch_size >= BATCH_TILE)
        return dim3(batch_num_blocks((long long)num_rows * BATCH_TILE), (batch_size + BATCH_TILE - 1) / BATCH_TILE);
    return dim3(batch_num_blocks((long long)num_rows * batch_size), 1);
}

static void compute_next_primal_solution(batch_pdhg_solver_state_t *state,
                                         const int k_offset,
                                         const double reflection_coefficient,
                                         bool is_major);
static void compute_next_dual_solution(batch_pdhg_solver_state_t *state,
                                       const int k_offset,
                                       const double reflection_coefficient,
                                       bool is_major);
static void sync_step_sizes_to_gpu(batch_pdhg_solver_state_t *state);
static void sync_inner_count_to_gpu(batch_pdhg_solver_state_t *state);
static void sync_active_to_gpu(batch_pdhg_solver_state_t *state);
static void initialize_step_size_and_primal_weight(batch_pdhg_solver_state_t *state,
                                                   const batch_pdhg_parameters_t *params);
static void compute_problem_norms(batch_pdhg_solver_state_t *state, batch_norm_type_t optimality_norm);
static void transpose_matrix_structure(batch_pdhg_solver_state_t *state);
static void copy_matrix_values(batch_pdhg_solver_state_t *state, const double *host_values, double **values);

batch_result_t *batch_solve_lp_problem(const batch_lp_problem_t *problem, const batch_pdhg_parameters_t *params)
{
    batch_pdhg_solver_state_t *state = batch_initialize_solver_state(problem, params);
    if (state == NULL)
    {
        return NULL;
    }
    batch_optimize(state, params);
    batch_result_t *result = create_result_from_state(state);
    batch_pdhg_solver_state_free(state);
    return result;
}

// One window after its first iteration, with the device half of the termination check.
static void enqueue_check_window(batch_pdhg_solver_state_t *state, int frequency)
{
    for (int i = 2; i <= frequency - 1; i++)
    {
        compute_next_primal_solution(state, i, state->reflection_coefficient, false);
        compute_next_dual_solution(state, i, state->reflection_coefficient, false);
    }

    compute_next_primal_solution(state, frequency, state->reflection_coefficient, true);
    compute_next_dual_solution(state, frequency, state->reflection_coefficient, true);

    // termination check; the copy to the host stays outside the graph
    batch_compute_fixed_point_error_device(state);
    batch_compute_residual_device(state);
    if (state->detect_infeasibility)
    {
        batch_compute_infeasibility_device(state);
    }
}

static void run_check_window(batch_pdhg_solver_state_t *state, int frequency)
{
    if (!state->use_cuda_graph)
    {
        enqueue_check_window(state, frequency);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    if (state->check_graph_exec == NULL || state->check_graph_frequency != frequency ||
        state->check_graph_detect != state->detect_infeasibility)
    {
        destroy_graph_exec(&state->check_graph_exec);
        // Start CUDA graph capture; the counts, step sizes and active mask are read from device memory.
        cudaGraph_t graph;
        CUDA_CHECK(cudaStreamBeginCapture(state->stream, cudaStreamCaptureModeGlobal));
        enqueue_check_window(state, frequency);
        CUDA_CHECK(cudaStreamEndCapture(state->stream, &graph));
        CUDA_CHECK(cudaGraphInstantiateWithFlags(&state->check_graph_exec, graph, 0));
        CUDA_CHECK(cudaGraphDestroy(graph));
        state->check_graph_frequency = frequency;
        state->check_graph_detect = state->detect_infeasibility;
    }
    CUDA_CHECK(cudaGraphLaunch(state->check_graph_exec, state->stream));
}

void batch_begin_solve(batch_pdhg_solver_state_t *state)
{
    CUDA_CHECK(cudaSetDevice(state->device));
    const int batch_size = state->batch_size;
    // every instance restarts at its PDHG point
    batch_perform_restart(state, NULL);
    for (int b = 0; b < batch_size; ++b)
    {
        state->active[b] = 1;
        state->termination_reason[b] = BATCH_TERMINATION_REASON_UNSPECIFIED;
        state->iteration_count[b] = 0;
        state->last_trial_fixed_point_error[b] = INFINITY;
        // the primal weights and the PID terms carry over
        state->best_primal_dual_residual_gap[b] = INFINITY;
        state->max_primal_ray_infeasibility[b] = 0.0;
        state->primal_ray_linear_objective[b] = 0.0;
        state->primal_ray_certificate_error[b] = INFINITY;
        state->max_dual_ray_infeasibility[b] = 0.0;
        state->dual_ray_objective[b] = 0.0;
        state->dual_ray_certificate_error[b] = INFINITY;
    }
    sync_active_to_gpu(state);
    state->total_count = 0;
    state->total_restart_count = 0;
    state->logged_restart_count = 0;
    state->cumulative_time_sec = 0.0;
    state->restart_pending = false;
    state->solve_checked = false;
}

int batch_iterate(batch_pdhg_solver_state_t *state,
                  const batch_pdhg_parameters_t *params,
                  int num_iterations,
                  bool check_termination)
{
    batch_pdhg_parameters_t default_params;
    if (params == NULL)
    {
        batch_set_default_parameters(&default_params);
        params = &default_params;
    }
    char error_message[256];
    if (batch_validate_parameters(params, error_message, sizeof(error_message)) != 0)
    {
        fprintf(stderr, "Error: %s.\n", error_message);
        exit(EXIT_FAILURE);
    }
    CUDA_CHECK(cudaSetDevice(state->device));
    const int batch_size = state->batch_size;
    const int frequency = params->termination_evaluation_frequency;

    // eps_infeasible_relative == 0 turns the detection off, as in cuPDLPx
    const batch_infeasibility_detection_t detection =
        check_termination && params->termination_criteria.eps_infeasible_relative > 0.0
        ? params->infeasibility_detection
        : BATCH_INFEASIBILITY_DETECTION_OFF;
    const double objective_margin = params->termination_criteria.infeasible_ray_objective_margin;
    if (detection != BATCH_INFEASIBILITY_DETECTION_OFF)
    {
        long long rows = state->num_variables > state->num_constraints ? state->num_variables : state->num_constraints;
        if (rows * INFEAS_NUM_CANDIDATES * batch_size > BATCH_MAX_ENTRIES)
        {
            fprintf(stderr,
                    "Error: infeasibility detection needs %d * batch_size * max(num_variables, num_constraints) "
                    "<= %d; set infeasibility_detection = BATCH_INFEASIBILITY_DETECTION_OFF.\n",
                    INFEAS_NUM_CANDIDATES,
                    BATCH_MAX_ENTRIES);
            exit(EXIT_FAILURE);
        }
    }
    // ON: the candidates are part of every check (cuPDLPx); FINAL: of the last one only
    state->detect_infeasibility = detection == BATCH_INFEASIBILITY_DETECTION_ON;
    if (state->detect_infeasibility && state->infeas_ctx == NULL)
    {
        state->infeas_ctx = batch_infeasibility_context_create(state);
    }

    int num_active = 0;
    for (int b = 0; b < batch_size; ++b)
    {
        num_active += state->active[b] ? 1 : 0;
    }
    unsigned char *checked = (unsigned char *)safe_malloc(batch_size);

    if (!state->solve_checked)
    {
        batch_print_initial_info(params, state);

        // residuals of the starting point; also runs every check kernel once before the capture
        batch_display_iteration_header(params);
        batch_compute_fixed_point_error_device(state);
        batch_compute_residual_device(state);
        if (state->detect_infeasibility)
        {
            batch_compute_infeasibility_device(state);
        }
        batch_fetch_device_scalars(state);
        batch_compute_residual_host(state, params->optimality_norm);
        memcpy(checked, state->active, batch_size);
        batch_display_iteration_stats(state, params, checked);

        state->start_time = batch_wall_time();
        state->solve_checked = true;
    }

    // whole windows until num_iterations more iterations have run
    const long long target = (long long)state->total_count + (num_iterations > 0 ? num_iterations : 0);
    while (num_active > 0 && state->total_count < target &&
           (!check_termination || state->total_count < params->termination_criteria.iteration_limit))
    {
        sync_inner_count_to_gpu(state);
        compute_next_primal_solution(state, 1, state->reflection_coefficient, true);
        compute_next_dual_solution(state, 1, state->reflection_coefficient, true);

        if (state->restart_pending)
        {
            // the fixed point error at the start of the new inner loop
            batch_compute_fixed_point_error(state);
            for (int b = 0; b < batch_size; ++b)
            {
                if (state->restart_mask[b])
                {
                    state->initial_fixed_point_error[b] = state->fixed_point_error[b];
                }
            }
            state->restart_pending = false;
        }

        run_check_window(state, frequency);
        for (int b = 0; b < batch_size; ++b)
        {
            state->inner_count[b] += frequency;
        }
        state->total_count += frequency;

        batch_fetch_device_scalars(state);
        batch_compute_fixed_point_error_host(state);
        batch_compute_residual_host(state, params->optimality_norm);
        if (state->detect_infeasibility)
        {
            batch_compute_infeasibility_host(state, objective_margin);
        }

        // Check Termination
        state->cumulative_time_sec = batch_wall_time() - state->start_time;
        memcpy(checked, state->active, batch_size);
        if (check_termination)
        {
            if (detection == BATCH_INFEASIBILITY_DETECTION_FINAL &&
                (state->total_count >= params->termination_criteria.iteration_limit ||
                 state->cumulative_time_sec >= params->termination_criteria.time_sec_limit))
            {
                // a limit stops every running instance: test it once for infeasibility first
                if (state->infeas_ctx == NULL)
                {
                    state->infeas_ctx = batch_infeasibility_context_create(state);
                }
                batch_compute_infeasibility(state, objective_margin);
            }
            batch_check_termination_criteria(state, &params->termination_criteria);
        }

        // adaptive restarts of the instances that go on
        int num_restarts = 0;
        num_active = 0;
        for (int b = 0; b < batch_size; ++b)
        {
            state->restart_mask[b] = 0;
            if (!state->active[b])
            {
                continue;
            }
            ++num_active;
            if (batch_should_do_adaptive_restart(state, b, &params->restart_params, frequency))
            {
                state->restart_mask[b] = 1;
                ++num_restarts;
            }
        }
        if (num_restarts > 0)
        {
            perform_restart(state, params);
            state->restart_pending = true;
        }
        if (memcmp(checked, state->active, batch_size) != 0)
        {
            sync_active_to_gpu(state);
        }

        batch_display_iteration_stats(state, params, checked);
    }

    state->cumulative_time_sec = batch_wall_time() - state->start_time;
    // the inner counts on the device for batch_run_pdhg_iterations
    sync_inner_count_to_gpu(state);
    CUDA_CHECK(cudaStreamSynchronize(state->stream));
    state->detect_infeasibility = false;
    free(checked);
    return num_active;
}

void batch_optimize(batch_pdhg_solver_state_t *state, const batch_pdhg_parameters_t *params)
{
    batch_pdhg_parameters_t default_params;
    if (params == NULL)
    {
        batch_set_default_parameters(&default_params);
        params = &default_params;
    }
    batch_begin_solve(state);
    batch_iterate(state, params, INT32_MAX, true);

    // instances still running reached the iteration limit
    for (int b = 0; b < state->batch_size; ++b)
    {
        if (state->active[b])
        {
            state->termination_reason[b] = BATCH_TERMINATION_REASON_ITERATION_LIMIT;
            state->iteration_count[b] = state->total_count;
        }
    }
    batch_final_log(state, params);

    // leave every instance active for batch_run_pdhg_iterations
    memset(state->active, 1, state->batch_size);
    sync_active_to_gpu(state);
    CUDA_CHECK(cudaStreamSynchronize(state->stream));
}

// cuPDLPx perform_restart for the instances with restart_mask[b] != 0
static void perform_restart(batch_pdhg_solver_state_t *state, const batch_pdhg_parameters_t *params)
{
    const int batch_size = state->batch_size;
    const batch_restart_parameters_t *restart_params = &params->restart_params;
    batch_launch_restart_reductions(state);
    batch_fetch_device_scalars(state);
    const double *restart_primal_sq = state->scalars_h + (size_t)SCALAR_RESTART_PRIMAL_SQ * batch_size;
    const double *restart_dual_sq = state->scalars_h + (size_t)SCALAR_RESTART_DUAL_SQ * batch_size;

    for (int b = 0; b < batch_size; ++b)
    {
        if (!state->restart_mask[b])
        {
            continue;
        }
        state->restart_count[b]++;
        state->total_restart_count++;
        double primal_dist = sqrt(restart_primal_sq[b]);
        double dual_dist = sqrt(restart_dual_sq[b]);

        double ratio_infeas = state->relative_dual_residual[b] / state->relative_primal_residual[b];

        if (primal_dist > 1e-16 && dual_dist > 1e-16 && primal_dist < 1e12 && dual_dist < 1e12 && ratio_infeas > 1e-8 &&
            ratio_infeas < 1e8)
        {
            double error = log(dual_dist) - log(primal_dist) - log(state->primal_weight[b]);
            state->primal_weight_error_sum[b] *= restart_params->i_smooth;
            state->primal_weight_error_sum[b] += error;
            double delta_error = error - state->primal_weight_last_error[b];
            state->primal_weight[b] *=
                exp(restart_params->k_p * error + restart_params->k_i * state->primal_weight_error_sum[b] +
                    restart_params->k_d * delta_error);
            state->primal_weight_last_error[b] = error;
        }
        else
        {
            state->primal_weight[b] = state->best_primal_weight[b];
            state->primal_weight_error_sum[b] = 0.0;
            state->primal_weight_last_error[b] = 0.0;
        }

        double primal_dual_residual_gap =
            fabs(log10(state->relative_dual_residual[b] / state->relative_primal_residual[b]));
        if (primal_dual_residual_gap < state->best_primal_dual_residual_gap[b])
        {
            state->best_primal_dual_residual_gap[b] = primal_dual_residual_gap;
            state->best_primal_weight[b] = state->primal_weight[b];
        }

        state->inner_count[b] = 0;
        state->last_trial_fixed_point_error[b] = INFINITY;
    }

    CUDA_CHECK(
        cudaMemcpyAsync(state->d_restart_mask, state->restart_mask, batch_size, cudaMemcpyHostToDevice, state->stream));
    perform_restart_kernel<<<state->num_blocks_primal_batch, THREADS_PER_BLOCK, 0, state->stream>>>(
        state->current_primal_solution,
        state->initial_primal_solution,
        state->pdhg_primal_solution,
        state->d_restart_mask,
        state->num_variables * batch_size,
        batch_size);
    perform_restart_kernel<<<state->num_blocks_dual_batch, THREADS_PER_BLOCK, 0, state->stream>>>(
        state->current_dual_solution,
        state->initial_dual_solution,
        state->pdhg_dual_solution,
        state->d_restart_mask,
        state->num_constraints * batch_size,
        batch_size);
    CUDA_CHECK(cudaGetLastError());

    sync_step_sizes_to_gpu(state);
}

static void sync_inner_count_to_gpu(batch_pdhg_solver_state_t *state)
{
    CUDA_CHECK(cudaMemcpyAsync(state->d_inner_count,
                               state->inner_count,
                               state->batch_size * sizeof(int),
                               cudaMemcpyHostToDevice,
                               state->stream));
}

static void sync_active_to_gpu(batch_pdhg_solver_state_t *state)
{
    CUDA_CHECK(
        cudaMemcpyAsync(state->d_active, state->active, state->batch_size, cudaMemcpyHostToDevice, state->stream));
}

static batch_result_t *create_result_from_state(batch_pdhg_solver_state_t *state)
{
    const int batch_size = state->batch_size;
    const int n_vars = state->num_variables;
    const int n_cons = state->num_constraints;
    batch_result_t *results = (batch_result_t *)safe_calloc(1, sizeof(batch_result_t));

    // Compute reduced cost
    batch_spmm_ATx(state->sparse_handle, state->spmm_ctx, state->pdhg_dual_solution, state->dual_product);
    compute_and_rescale_reduced_cost_kernel<<<state->num_blocks_primal_batch, THREADS_PER_BLOCK, 0, state->stream>>>(
        state->layout_buffer,
        batch_variable_data(state),
        state->dual_product,
        state->variable_rescaling,
        state->matrix_columns,
        state->d_objective_vector_rescaling,
        n_vars,
        batch_size);
    results->reduced_cost = (double *)safe_malloc((size_t)n_vars * batch_size * sizeof(double));
    CUDA_CHECK(cudaMemcpyAsync(results->reduced_cost,
                               state->layout_buffer,
                               (size_t)n_vars * batch_size * sizeof(double),
                               cudaMemcpyDeviceToHost,
                               state->stream));
    CUDA_CHECK(cudaStreamSynchronize(state->stream));

    results->primal_solution = (double *)safe_malloc((size_t)n_vars * batch_size * sizeof(double));
    results->dual_solution = (double *)safe_malloc((size_t)n_cons * batch_size * sizeof(double));
    batch_get_solution(state, results->primal_solution, results->dual_solution);

    results->num_variables = n_vars;
    results->num_constraints = n_cons;
    results->num_nonzeros = state->constraint_matrix->num_nonzeros;
    results->batch_size = batch_size;
    results->total_count = state->total_count;
    results->rescaling_time_sec = state->rescaling_time_sec;
    results->cumulative_time_sec = state->cumulative_time_sec;

#define COPY_PER_INSTANCE(field, type)                                                                                 \
    results->field = (type *)safe_malloc(batch_size * sizeof(type));                                                   \
    memcpy(results->field, state->field, batch_size * sizeof(type));

    COPY_PER_INSTANCE(iteration_count, int);
    COPY_PER_INSTANCE(absolute_primal_residual, double);
    COPY_PER_INSTANCE(relative_primal_residual, double);
    COPY_PER_INSTANCE(absolute_dual_residual, double);
    COPY_PER_INSTANCE(relative_dual_residual, double);
    COPY_PER_INSTANCE(primal_objective_value, double);
    COPY_PER_INSTANCE(dual_objective_value, double);
    COPY_PER_INSTANCE(objective_gap, double);
    COPY_PER_INSTANCE(relative_objective_gap, double);
    COPY_PER_INSTANCE(max_primal_ray_infeasibility, double);
    COPY_PER_INSTANCE(max_dual_ray_infeasibility, double);
    COPY_PER_INSTANCE(primal_ray_linear_objective, double);
    COPY_PER_INSTANCE(dual_ray_objective, double);
    COPY_PER_INSTANCE(termination_reason, batch_termination_reason_t);
#undef COPY_PER_INSTANCE

    return results;
}

void batch_result_free(batch_result_t *result)
{
    if (result == NULL)
    {
        return;
    }
    free(result->primal_solution);
    free(result->dual_solution);
    free(result->reduced_cost);
    free(result->iteration_count);
    free(result->absolute_primal_residual);
    free(result->relative_primal_residual);
    free(result->absolute_dual_residual);
    free(result->relative_dual_residual);
    free(result->primal_objective_value);
    free(result->dual_objective_value);
    free(result->objective_gap);
    free(result->relative_objective_gap);
    free(result->max_primal_ray_infeasibility);
    free(result->max_dual_ray_infeasibility);
    free(result->primal_ray_linear_objective);
    free(result->dual_ray_objective);
    free(result->termination_reason);
    free(result);
}

void batch_get_termination_reason(const batch_pdhg_solver_state_t *state, batch_termination_reason_t *reason)
{
    memcpy(reason, state->termination_reason, state->batch_size * sizeof(batch_termination_reason_t));
}

void batch_get_iteration_count(const batch_pdhg_solver_state_t *state, int *iteration_count)
{
    memcpy(iteration_count, state->iteration_count, state->batch_size * sizeof(int));
}

batch_pdhg_solver_state_t *batch_initialize_solver_state(const batch_lp_problem_t *working_problem,
                                                         const batch_pdhg_parameters_t *params)
{
    batch_pdhg_parameters_t default_params;
    if (params == NULL)
    {
        batch_set_default_parameters(&default_params);
        params = &default_params;
    }
    char error_message[256];
    if (batch_validate_parameters(params, error_message, sizeof(error_message)) != 0 ||
        batch_validate_problem(working_problem, error_message, sizeof(error_message)) != 0)
    {
        fprintf(stderr, "Error: %s.\n", error_message);
        return NULL;
    }
    if (params->device >= batch_get_device_count())
    {
        fprintf(stderr, "Error: no CUDA device %d.\n", params->device);
        return NULL;
    }

    double time_start = batch_wall_time();
    batch_pdhg_solver_state_t *state = (batch_pdhg_solver_state_t *)safe_calloc(1, sizeof(batch_pdhg_solver_state_t));

    int n_vars = working_problem->num_variables;
    int n_cons = working_problem->num_constraints;
    int batch_size = working_problem->batch_size;
    int nnz = working_problem->constraint_matrix_num_nonzeros;
    size_t var_bytes = (size_t)n_vars * batch_size * sizeof(double);
    size_t con_bytes = (size_t)n_cons * batch_size * sizeof(double);
    size_t batch_bytes = (size_t)batch_size * sizeof(double);

    state->num_variables = n_vars;
    state->num_constraints = n_cons;
    state->batch_size = batch_size;
    state->reflection_coefficient = params->reflection_coefficient;
    state->optimality_norm = params->optimality_norm;
    state->spmm_backend = params->spmm_backend;
    state->cusparse_spmm_algorithm = params->cusparse_spmm_algorithm;
    state->use_cuda_graph = params->use_cuda_graph;
    state->device = params->device;
    state->matrix_columns = working_problem->constraint_matrix_per_instance ? batch_size : 1;

    state->constraint_matrix = (cu_sparse_matrix_csr_t *)safe_calloc(1, sizeof(cu_sparse_matrix_csr_t));
    state->constraint_matrix_t = (cu_sparse_matrix_csr_t *)safe_calloc(1, sizeof(cu_sparse_matrix_csr_t));

    state->constraint_matrix->num_rows = n_cons;
    state->constraint_matrix->num_cols = n_vars;
    state->constraint_matrix->num_nonzeros = nnz;

    state->constraint_matrix_t->num_rows = n_vars;
    state->constraint_matrix_t->num_cols = n_cons;
    state->constraint_matrix_t->num_nonzeros = nnz;

    state->num_blocks_primal = (n_vars + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK;
    state->num_blocks_dual = (n_cons + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK;
    state->num_blocks_nnz = (nnz + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK;
    state->num_blocks_primal_batch = (n_vars * batch_size + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK;
    state->num_blocks_dual_batch = (n_cons * batch_size + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK;
    state->num_blocks_batch = (batch_size + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK;

    CUDA_CHECK(cudaSetDevice(state->device));
    CUDA_CHECK(cudaFree(0));
    CUDA_CHECK(cudaStreamCreate(&state->stream));
    CUSPARSE_CHECK(cusparseCreate(&state->sparse_handle));
    CUSPARSE_CHECK(cusparseSetStream(state->sparse_handle, state->stream));
    CUBLAS_CHECK(cublasCreate(&state->blas_handle));
    CUBLAS_CHECK(cublasSetPointerMode(state->blas_handle, CUBLAS_POINTER_MODE_HOST));
    CUBLAS_CHECK(cublasSetStream(state->blas_handle, state->stream));
    double time_cuda = batch_wall_time();

#define ALLOC_AND_COPY(dest, src, bytes)                                                                               \
    CUDA_CHECK(cudaMalloc(&dest, bytes));                                                                              \
    CUDA_CHECK(cudaMemcpy(dest, src, bytes, cudaMemcpyHostToDevice));

    // While the matrix is scaled, A^T reads the values of A through its value map.
    cu_sparse_matrix_csr_t *A = state->constraint_matrix, *AT = state->constraint_matrix_t;
    ALLOC_AND_COPY(A->row_ptr, working_problem->constraint_matrix_row_pointers, (n_cons + 1) * sizeof(int));
    ALLOC_AND_COPY(A->col_ind, working_problem->constraint_matrix_col_indices, nnz * sizeof(int));
    CUDA_CHECK(cudaMalloc(&A->row_ind, nnz * sizeof(int)));
    build_row_ind<<<state->num_blocks_dual, THREADS_PER_BLOCK, 0, state->stream>>>(A->row_ptr, n_cons, A->row_ind);
    CUDA_CHECK(cudaGetLastError());
    transpose_matrix_structure(state);
    copy_matrix_values(state, working_problem->constraint_matrix_values, &A->val);
    A->value_columns = AT->value_columns = state->matrix_columns;
    AT->val = A->val;
    double time_matrix = batch_wall_time();

    // one column for data common to the instances under a common matrix
    const int objective_columns =
        working_problem->objective_vector_shared && state->matrix_columns == 1 ? 1 : batch_size;
    const int variable_bound_columns =
        working_problem->variable_bounds_shared && state->matrix_columns == 1 ? 1 : batch_size;
    const int constraint_bound_columns =
        working_problem->constraint_bounds_shared && state->matrix_columns == 1 ? 1 : batch_size;
    state->objective_columns = objective_columns;
    state->variable_bound_columns = variable_bound_columns;
    state->constraint_bound_columns = constraint_bound_columns;
    CUDA_CHECK(cudaMalloc(&state->layout_buffer, var_bytes > con_bytes ? var_bytes : con_bytes));
    CUDA_CHECK(cudaMalloc(&state->variable_lower_bound, (size_t)n_vars * variable_bound_columns * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&state->variable_upper_bound, (size_t)n_vars * variable_bound_columns * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&state->objective_vector, (size_t)n_vars * objective_columns * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&state->constraint_lower_bound, (size_t)n_cons * constraint_bound_columns * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&state->constraint_upper_bound, (size_t)n_cons * constraint_bound_columns * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&state->initial_primal_solution, var_bytes));
    CUDA_CHECK(cudaMalloc(&state->initial_dual_solution, con_bytes));

    batch_copy_to_batch_layout(state,
                               state->variable_lower_bound,
                               working_problem->variable_lower_bound,
                               n_vars,
                               variable_bound_columns,
                               working_problem->variable_bounds_shared,
                               -INFINITY);
    batch_copy_to_batch_layout(state,
                               state->variable_upper_bound,
                               working_problem->variable_upper_bound,
                               n_vars,
                               variable_bound_columns,
                               working_problem->variable_bounds_shared,
                               INFINITY);
    batch_copy_to_batch_layout(state,
                               state->objective_vector,
                               working_problem->objective_vector,
                               n_vars,
                               objective_columns,
                               working_problem->objective_vector_shared,
                               0.0);
    batch_copy_to_batch_layout(state,
                               state->constraint_lower_bound,
                               working_problem->constraint_lower_bound,
                               n_cons,
                               constraint_bound_columns,
                               working_problem->constraint_bounds_shared,
                               -INFINITY);
    batch_copy_to_batch_layout(state,
                               state->constraint_upper_bound,
                               working_problem->constraint_upper_bound,
                               n_cons,
                               constraint_bound_columns,
                               working_problem->constraint_bounds_shared,
                               INFINITY);
    batch_copy_to_batch_layout(
        state, state->initial_primal_solution, working_problem->primal_start, n_vars, batch_size, false, 0.0);
    batch_copy_to_batch_layout(
        state, state->initial_dual_solution, working_problem->dual_start, n_cons, batch_size, false, 0.0);

#define ALLOC_ZERO(dest, bytes)                                                                                        \
    CUDA_CHECK(cudaMalloc(&dest, bytes));                                                                              \
    CUDA_CHECK(cudaMemset(dest, 0, bytes));

    ALLOC_ZERO(state->current_primal_solution, var_bytes);
    ALLOC_ZERO(state->pdhg_primal_solution, var_bytes);
    ALLOC_ZERO(state->reflected_primal_solution, var_bytes);
    ALLOC_ZERO(state->dual_product, var_bytes);
    ALLOC_ZERO(state->dual_slack, var_bytes);

    ALLOC_ZERO(state->current_dual_solution, con_bytes);
    ALLOC_ZERO(state->pdhg_dual_solution, con_bytes);
    ALLOC_ZERO(state->reflected_dual_solution, con_bytes);
    ALLOC_ZERO(state->primal_product, con_bytes);

    ALLOC_ZERO(state->d_constraint_bound_rescaling, batch_bytes);
    ALLOC_ZERO(state->d_objective_vector_rescaling, batch_bytes);
    ALLOC_ZERO(state->d_primal_step_size, batch_bytes);
    ALLOC_ZERO(state->d_dual_step_size, batch_bytes);
    ALLOC_ZERO(state->d_inner_count, batch_size * sizeof(int));
    ALLOC_ZERO(state->d_restart_mask, batch_size * sizeof(unsigned char));

    int max_groups = batch_reduce_groups(n_vars) > batch_reduce_groups(n_cons) ? batch_reduce_groups(n_vars)
                                                                               : batch_reduce_groups(n_cons);
    ALLOC_ZERO(state->reduce_partial, (size_t)max_groups * REDUCE_MAX_QUANTITIES * batch_bytes);
    ALLOC_ZERO(state->reduce_result, (size_t)2 * REDUCE_MAX_QUANTITIES * batch_bytes);
    CUDA_CHECK(
        cudaHostAlloc(&state->reduce_result_h, (size_t)2 * REDUCE_MAX_QUANTITIES * batch_bytes, cudaHostAllocDefault));

    // termination check
    ALLOC_ZERO(state->delta_dual_solution, con_bytes);
    ALLOC_ZERO(state->delta_dual_product, var_bytes);
    ALLOC_ZERO(state->scalars_d, (size_t)NUM_ALL_SCALARS * batch_bytes);
    CUDA_CHECK(cudaHostAlloc(&state->scalars_h, (size_t)NUM_ALL_SCALARS * batch_bytes, cudaHostAllocDefault));
    CUDA_CHECK(cudaMalloc(&state->d_active, batch_size * sizeof(unsigned char)));
    CUDA_CHECK(cudaMemset(state->d_active, 1, batch_size * sizeof(unsigned char)));

    state->absolute_primal_residual = (double *)safe_calloc(batch_size, sizeof(double));
    state->relative_primal_residual = (double *)safe_calloc(batch_size, sizeof(double));
    state->absolute_dual_residual = (double *)safe_calloc(batch_size, sizeof(double));
    state->relative_dual_residual = (double *)safe_calloc(batch_size, sizeof(double));
    state->primal_objective_value = (double *)safe_calloc(batch_size, sizeof(double));
    state->dual_objective_value = (double *)safe_calloc(batch_size, sizeof(double));
    state->objective_gap = (double *)safe_calloc(batch_size, sizeof(double));
    state->relative_objective_gap = (double *)safe_calloc(batch_size, sizeof(double));
    state->fixed_point_error = (double *)safe_calloc(batch_size, sizeof(double));
    state->initial_fixed_point_error = (double *)safe_calloc(batch_size, sizeof(double));
    state->last_trial_fixed_point_error = (double *)safe_calloc(batch_size, sizeof(double));
    state->primal_weight_error_sum = (double *)safe_calloc(batch_size, sizeof(double));
    state->primal_weight_last_error = (double *)safe_calloc(batch_size, sizeof(double));
    state->best_primal_weight = (double *)safe_calloc(batch_size, sizeof(double));
    state->initial_primal_weight = (double *)safe_calloc(batch_size, sizeof(double));
    state->best_primal_dual_residual_gap = (double *)safe_calloc(batch_size, sizeof(double));
    state->max_primal_ray_infeasibility = (double *)safe_calloc(batch_size, sizeof(double));
    state->primal_ray_linear_objective = (double *)safe_calloc(batch_size, sizeof(double));
    state->primal_ray_certificate_error = (double *)safe_calloc(batch_size, sizeof(double));
    state->max_dual_ray_infeasibility = (double *)safe_calloc(batch_size, sizeof(double));
    state->dual_ray_objective = (double *)safe_calloc(batch_size, sizeof(double));
    state->dual_ray_certificate_error = (double *)safe_calloc(batch_size, sizeof(double));
    state->inner_count = (int *)safe_calloc(batch_size, sizeof(int));
    state->restart_count = (int *)safe_calloc(batch_size, sizeof(int));
    state->iteration_count = (int *)safe_calloc(batch_size, sizeof(int));
    state->termination_reason =
        (batch_termination_reason_t *)safe_calloc(batch_size, sizeof(batch_termination_reason_t));
    state->restart_mask = (unsigned char *)safe_calloc(batch_size, sizeof(unsigned char));
    state->active = (unsigned char *)safe_malloc(batch_size * sizeof(unsigned char));
    memset(state->active, 1, batch_size * sizeof(unsigned char));

    CUDA_CHECK(cudaStreamSynchronize(state->stream));
    double time_data = batch_wall_time();

    // norms of the original data, before the rescaling
    compute_problem_norms(state, params->optimality_norm);
    double time_norms = batch_wall_time();

    rescale_info_t *rescale_info = batch_rescale_problem(params, state);

    state->constraint_rescaling = rescale_info->con_rescale;
    state->variable_rescaling = rescale_info->var_rescale;
    state->constraint_bound_rescaling = rescale_info->con_bound_rescale;
    state->objective_vector_rescaling = rescale_info->obj_vec_rescale;
    state->rescaling_time_sec = rescale_info->rescaling_time_sec;

    rescale_info->con_rescale = NULL;
    rescale_info->var_rescale = NULL;
    rescale_info->con_bound_rescale = NULL;
    rescale_info->obj_vec_rescale = NULL;
    batch_rescale_info_free(rescale_info);

    CUDA_CHECK(cudaMemcpy(
        state->current_primal_solution, state->initial_primal_solution, var_bytes, cudaMemcpyDeviceToDevice));
    CUDA_CHECK(
        cudaMemcpy(state->current_dual_solution, state->initial_dual_solution, con_bytes, cudaMemcpyDeviceToDevice));
    CUDA_CHECK(
        cudaMemcpy(state->pdhg_primal_solution, state->initial_primal_solution, var_bytes, cudaMemcpyDeviceToDevice));
    CUDA_CHECK(
        cudaMemcpy(state->pdhg_dual_solution, state->initial_dual_solution, con_bytes, cudaMemcpyDeviceToDevice));

    CUDA_CHECK(cudaFree(A->row_ind));
    A->row_ind = NULL;
    if (state->matrix_columns == 1)
    {
        // A^T of a common matrix keeps its own copy of the values, read in order as in cuPDLPx
        CUDA_CHECK(cudaMalloc(&AT->val, nnz * sizeof(double)));
        gather_values_kernel<<<state->num_blocks_nnz, THREADS_PER_BLOCK, 0, state->stream>>>(
            A->val, AT->value_map, nnz, AT->val);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaStreamSynchronize(state->stream));
        CUDA_CHECK(cudaFree(AT->value_map));
        AT->value_map = NULL;
    }
    double time_rescale = batch_wall_time();

    state->spmm_ctx = batch_spmm_ctx_create(state->sparse_handle,
                                            state->stream,
                                            state->constraint_matrix,
                                            state->constraint_matrix_t,
                                            batch_size,
                                            state->spmm_backend,
                                            params->cusparse_spmm_algorithm,
                                            false,
                                            state->pdhg_primal_solution,
                                            state->primal_product,
                                            state->pdhg_dual_solution,
                                            state->dual_product);

    state->primal_weight = (double *)safe_malloc(batch_bytes);
    double time_misc = batch_wall_time();
    initialize_step_size_and_primal_weight(state, params);
    sync_step_sizes_to_gpu(state);
    state->base_step_size = (double *)safe_malloc(batch_bytes);
    memcpy(state->base_step_size, state->step_size, batch_bytes);
    for (int b = 0; b < batch_size; ++b)
    {
        state->best_primal_weight[b] = state->primal_weight[b];
        state->initial_primal_weight[b] = state->primal_weight[b];
    }
    batch_begin_solve(state);
    CUDA_CHECK(cudaStreamSynchronize(state->stream));
    double time_end = batch_wall_time();

    if (params->verbose)
    {
        printf("  Batch                : %d instances of %d variables, %d constraints, %d nonzeros\n",
               batch_size,
               n_vars,
               n_cons,
               nnz);
        printf("  SpMM backend         : %s, CUDA graph %s\n",
               state->spmm_backend == BATCH_SPMM_FUSED ? "fused" : "cusparse",
               state->use_cuda_graph ? "on" : "off");
        printf("  Setup time           : %.3f sec (CUDA handles %.3f, matrix %.3f, batch data %.3f, norms %.3f, "
               "rescaling %.3f, other %.3f, step size %.3f)\n",
               time_end - time_start,
               time_cuda - time_start,
               time_matrix - time_cuda,
               time_data - time_matrix,
               time_norms - time_data,
               time_rescale - time_norms,
               time_misc - time_rescale,
               time_end - time_misc);
    }
    return state;
}

// cuPDLPx objective_vector_norm and constraint_bound_norm of every instance
static void compute_problem_norms(batch_pdhg_solver_state_t *state, batch_norm_type_t optimality_norm)
{
    const int batch_size = state->batch_size;
    const int objective_columns = state->objective_columns, constraint_bound_columns = state->constraint_bound_columns;
    double *objective_result = state->reduce_result;
    double *bound_result = state->reduce_result + 2 * batch_size;

    dim3 block(REDUCE_BLOCK_X, REDUCE_BLOCK_Y);
    int groups = batch_reduce_groups(state->num_variables);
    dim3 grid((objective_columns + REDUCE_BLOCK_X - 1) / REDUCE_BLOCK_X, groups);
    compute_objective_norm_kernel<<<grid, block, 0, state->stream>>>(
        state->objective_vector, state->num_variables, objective_columns, state->reduce_partial);
    CUDA_CHECK(cudaGetLastError());
    batch_sum_column_partials(state, groups, 2, 1u << 1, objective_columns, objective_result);

    groups = batch_reduce_groups(state->num_constraints);
    grid = dim3((constraint_bound_columns + REDUCE_BLOCK_X - 1) / REDUCE_BLOCK_X, groups);
    compute_constraint_bound_norm_kernel<<<grid, block, 0, state->stream>>>(state->constraint_lower_bound,
                                                                            state->constraint_upper_bound,
                                                                            state->num_constraints,
                                                                            constraint_bound_columns,
                                                                            state->reduce_partial);
    CUDA_CHECK(cudaGetLastError());
    batch_sum_column_partials(state, groups, 2, 1u << 1, constraint_bound_columns, bound_result);

    CUDA_CHECK(cudaMemcpyAsync(state->reduce_result_h,
                               state->reduce_result,
                               4 * batch_size * sizeof(double),
                               cudaMemcpyDeviceToHost,
                               state->stream));
    CUDA_CHECK(cudaStreamSynchronize(state->stream));

    state->objective_vector_norm = (double *)safe_malloc(batch_size * sizeof(double));
    state->constraint_bound_norm = (double *)safe_malloc(batch_size * sizeof(double));
    const double *objective_h = state->reduce_result_h;
    const double *bound_h = state->reduce_result_h + 2 * batch_size;
    bool linf = optimality_norm == BATCH_NORM_TYPE_L_INF;
    for (int b = 0; b < batch_size; ++b)
    {
        int objective_column = batch_column(objective_columns, b),
            bound_column = batch_column(constraint_bound_columns, b);
        state->objective_vector_norm[b] =
            linf ? objective_h[objective_columns + objective_column] : sqrt(objective_h[objective_column]);
        state->constraint_bound_norm[b] =
            linf ? bound_h[constraint_bound_columns + bound_column] : sqrt(bound_h[bound_column]);
    }
}

static void initialize_step_size_and_primal_weight(batch_pdhg_solver_state_t *state,
                                                   const batch_pdhg_parameters_t *params)
{
    const int batch_size = state->batch_size, columns = state->matrix_columns;
    state->max_singular_value = (double *)safe_malloc(batch_size * sizeof(double));
    state->step_size = (double *)safe_malloc(batch_size * sizeof(double));

    double *sigma = (double *)safe_malloc(columns * sizeof(double));
    sv_estimator_status_t *status = (sv_estimator_status_t *)safe_malloc(columns * sizeof(sv_estimator_status_t));
    int iterations = 0;
    const char *source = "power iteration";
    if (params->max_singular_value > 0.0 || params->sv_estimate == BATCH_SV_POCK_CHAMBOLLE_BOUND)
    {
        // given, or the bound 1 of the Pock-Chambolle scaling
        bool given = params->max_singular_value > 0.0;
        source = given ? "given" : "Pock-Chambolle bound";
        for (int c = 0; c < columns; ++c)
        {
            sigma[c] = given ? params->max_singular_value : 1.0;
            status[c] = SV_ESTIMATOR_CONVERGED;
        }
    }
    else
    {
        iterations = batch_estimate_max_singular_values(state, params->sv_max_iter, params->sv_tol, sigma, status);
    }
    int converged = 0, degenerate = 0;
    for (int c = 0; c < columns; ++c)
    {
        converged += status[c] == SV_ESTIMATOR_CONVERGED;
        degenerate += status[c] == SV_ESTIMATOR_DEGENERATE;
    }
    for (int b = 0; b < batch_size; ++b)
    {
        int c = batch_column(columns, b);
        state->max_singular_value[b] = sigma[c];
        state->step_size[b] = status[c] == SV_ESTIMATOR_DEGENERATE ? 1.0 : 0.998 / sigma[c];
    }
    if (params->verbose)
    {
        double sv_min = INFINITY, sv_max = 0.0;
        for (int c = 0; c < columns; ++c)
        {
            if (status[c] == SV_ESTIMATOR_DEGENERATE)
                continue;
            sv_min = fmin(sv_min, sigma[c]);
            sv_max = fmax(sv_max, sigma[c]);
        }
        printf("\nStep size (%s%s)\n", source, columns > 1 ? ", one per instance" : "");
        if (iterations > 0)
        {
            printf("  Power iterations   : %d (%d converged, %d degenerate, %d not converged)\n",
                   iterations,
                   converged,
                   degenerate,
                   columns - converged - degenerate);
        }
        if (sv_max > 0.0)
        {
            printf("  Max singular value : %.4e .. %.4e\n", sv_min, sv_max);
            printf("  Step size          : %.4e .. %.4e\n", 0.998 / sv_max, 0.998 / sv_min);
        }
    }
    free(sigma);
    free(status);

    for (int b = 0; b < batch_size; ++b)
    {
        if (params->bound_objective_rescaling)
        {
            state->primal_weight[b] = 1.0;
        }
        else
        {
            state->primal_weight[b] = (state->objective_vector_norm[b] + 1.0) / (state->constraint_bound_norm[b] + 1.0);
        }
    }
}

static void sync_step_sizes_to_gpu(batch_pdhg_solver_state_t *state)
{
    const int batch_size = state->batch_size;
    double *current_primal_step = (double *)safe_malloc(batch_size * sizeof(double));
    double *current_dual_step = (double *)safe_malloc(batch_size * sizeof(double));
    for (int b = 0; b < batch_size; ++b)
    {
        current_primal_step[b] = state->step_size[b] / state->primal_weight[b];
        current_dual_step[b] = state->step_size[b] * state->primal_weight[b];
    }
    // pageable source: the copies return once the data is staged
    CUDA_CHECK(cudaMemcpyAsync(state->d_primal_step_size,
                               current_primal_step,
                               batch_size * sizeof(double),
                               cudaMemcpyHostToDevice,
                               state->stream));
    CUDA_CHECK(cudaMemcpyAsync(state->d_dual_step_size,
                               current_dual_step,
                               batch_size * sizeof(double),
                               cudaMemcpyHostToDevice,
                               state->stream));
    free(current_primal_step);
    free(current_dual_step);
}

// One window: iterations 1..num_iterations, the first and the last major (cuPDLPx main loop).
static void enqueue_pdhg_iterations(batch_pdhg_solver_state_t *state, int num_iterations)
{
    for (int i = 1; i <= num_iterations; i++)
    {
        bool is_major = (i == 1 || i == num_iterations);
        compute_next_primal_solution(state, i, state->reflection_coefficient, is_major);
        compute_next_dual_solution(state, i, state->reflection_coefficient, is_major);
    }
    add_inner_count_kernel<<<state->num_blocks_batch, THREADS_PER_BLOCK, 0, state->stream>>>(
        state->d_inner_count, state->batch_size, num_iterations);
}

void batch_run_pdhg_iterations(batch_pdhg_solver_state_t *state, int num_iterations)
{
    if (num_iterations <= 0)
    {
        return;
    }
    CUDA_CHECK(cudaSetDevice(state->device));
    if (!state->use_cuda_graph)
    {
        enqueue_pdhg_iterations(state, num_iterations);
        CUDA_CHECK(cudaGetLastError());
    }
    else
    {
        if (state->graph_exec == NULL || state->graph_num_iterations != num_iterations)
        {
            destroy_graph_exec(&state->graph_exec);
            // Start CUDA graph capture; the counts and step sizes are read from device memory.
            cudaGraph_t graph;
            CUDA_CHECK(cudaStreamBeginCapture(state->stream, cudaStreamCaptureModeGlobal));
            enqueue_pdhg_iterations(state, num_iterations);
            CUDA_CHECK(cudaStreamEndCapture(state->stream, &graph));
            CUDA_CHECK(cudaGraphInstantiateWithFlags(&state->graph_exec, graph, 0));
            CUDA_CHECK(cudaGraphDestroy(graph));
            state->graph_num_iterations = num_iterations;
        }
        CUDA_CHECK(cudaGraphLaunch(state->graph_exec, state->stream));
    }
    state->total_count += num_iterations;
    for (int b = 0; b < state->batch_size; ++b)
    {
        state->inner_count[b] += num_iterations;
    }
}

void batch_perform_restart(batch_pdhg_solver_state_t *state, const unsigned char *restart_mask)
{
    CUDA_CHECK(cudaSetDevice(state->device));
    const int batch_size = state->batch_size;
    if (restart_mask)
    {
        CUDA_CHECK(
            cudaMemcpyAsync(state->d_restart_mask, restart_mask, batch_size, cudaMemcpyHostToDevice, state->stream));
    }
    else
    {
        CUDA_CHECK(cudaMemsetAsync(state->d_restart_mask, 1, batch_size, state->stream));
    }
    perform_restart_kernel<<<state->num_blocks_primal_batch, THREADS_PER_BLOCK, 0, state->stream>>>(
        state->current_primal_solution,
        state->initial_primal_solution,
        state->pdhg_primal_solution,
        state->d_restart_mask,
        state->num_variables * batch_size,
        batch_size);
    perform_restart_kernel<<<state->num_blocks_dual_batch, THREADS_PER_BLOCK, 0, state->stream>>>(
        state->current_dual_solution,
        state->initial_dual_solution,
        state->pdhg_dual_solution,
        state->d_restart_mask,
        state->num_constraints * batch_size,
        batch_size);
    reset_inner_count_kernel<<<state->num_blocks_batch, THREADS_PER_BLOCK, 0, state->stream>>>(
        state->d_inner_count, state->d_restart_mask, batch_size);
    CUDA_CHECK(cudaGetLastError());
    for (int b = 0; b < batch_size; ++b)
    {
        if (restart_mask == NULL || restart_mask[b])
        {
            state->inner_count[b] = 0;
        }
    }
}

void batch_set_primal_weight(batch_pdhg_solver_state_t *state, const double *primal_weight)
{
    CUDA_CHECK(cudaSetDevice(state->device));
    memcpy(state->primal_weight, primal_weight, state->batch_size * sizeof(double));
    sync_step_sizes_to_gpu(state);
}

void batch_get_primal_weight(const batch_pdhg_solver_state_t *state, double *primal_weight)
{
    memcpy(primal_weight, state->primal_weight, (size_t)state->batch_size * sizeof(double));
}

void batch_reset_primal_weight(batch_pdhg_solver_state_t *state)
{
    CUDA_CHECK(cudaSetDevice(state->device));
    for (int b = 0; b < state->batch_size; ++b)
    {
        state->primal_weight[b] = state->initial_primal_weight[b];
        state->best_primal_weight[b] = state->initial_primal_weight[b];
        state->primal_weight_error_sum[b] = 0.0;
        state->primal_weight_last_error[b] = 0.0;
    }
    sync_step_sizes_to_gpu(state);
}

void batch_get_solution(batch_pdhg_solver_state_t *state, double *primal_solution, double *dual_solution)
{
    CUDA_CHECK(cudaSetDevice(state->device));
    const int batch_size = state->batch_size;
    if (primal_solution)
    {
        rescale_solution_kernel<<<state->num_blocks_primal_batch, THREADS_PER_BLOCK, 0, state->stream>>>(
            state->pdhg_primal_solution,
            state->variable_rescaling,
            state->matrix_columns,
            state->d_constraint_bound_rescaling,
            state->num_variables,
            batch_size,
            state->layout_buffer);
        CUDA_CHECK(cudaMemcpyAsync(primal_solution,
                                   state->layout_buffer,
                                   (size_t)state->num_variables * batch_size * sizeof(double),
                                   cudaMemcpyDeviceToHost,
                                   state->stream));
        CUDA_CHECK(cudaStreamSynchronize(state->stream));
    }
    if (dual_solution)
    {
        rescale_solution_kernel<<<state->num_blocks_dual_batch, THREADS_PER_BLOCK, 0, state->stream>>>(
            state->pdhg_dual_solution,
            state->constraint_rescaling,
            state->matrix_columns,
            state->d_objective_vector_rescaling,
            state->num_constraints,
            batch_size,
            state->layout_buffer);
        CUDA_CHECK(cudaMemcpyAsync(dual_solution,
                                   state->layout_buffer,
                                   (size_t)state->num_constraints * batch_size * sizeof(double),
                                   cudaMemcpyDeviceToHost,
                                   state->stream));
        CUDA_CHECK(cudaStreamSynchronize(state->stream));
    }
}

void batch_synchronize(batch_pdhg_solver_state_t *state)
{
    CUDA_CHECK(cudaSetDevice(state->device));
    CUDA_CHECK(cudaStreamSynchronize(state->stream));
}

int batch_get_total_count(const batch_pdhg_solver_state_t *state)
{
    return state->total_count;
}

double batch_get_step_size(const batch_pdhg_solver_state_t *state)
{
    double step_size = state->step_size[0];
    for (int b = 1; b < state->batch_size; ++b)
        step_size = fmin(step_size, state->step_size[b]);
    return step_size;
}

double batch_get_max_singular_value(const batch_pdhg_solver_state_t *state)
{
    double value = state->max_singular_value[0];
    for (int b = 1; b < state->batch_size; ++b)
        value = fmax(value, state->max_singular_value[b]);
    return value;
}

void batch_get_step_sizes(const batch_pdhg_solver_state_t *state, double *step_size)
{
    memcpy(step_size, state->step_size, state->batch_size * sizeof(double));
}

void batch_get_max_singular_values(const batch_pdhg_solver_state_t *state, double *max_singular_value)
{
    memcpy(max_singular_value, state->max_singular_value, state->batch_size * sizeof(double));
}

double batch_get_rescaling_time(const batch_pdhg_solver_state_t *state)
{
    return state->rescaling_time_sec;
}

#define FREE_DEVICE(ptr)                                                                                               \
    if (ptr)                                                                                                           \
    {                                                                                                                  \
        CUDA_CHECK(cudaFree(ptr));                                                                                     \
        ptr = NULL;                                                                                                    \
    }

static void destroy_graph_exec(cudaGraphExec_t *graph_exec)
{
    if (*graph_exec)
    {
        CUDA_CHECK(cudaGraphExecDestroy(*graph_exec));
        *graph_exec = NULL;
    }
}

void batch_release_graphs(batch_pdhg_solver_state_t *state)
{
    destroy_graph_exec(&state->graph_exec);
    destroy_graph_exec(&state->check_graph_exec);
}

static void free_csr_matrix(cu_sparse_matrix_csr_t *matrix)
{
    if (matrix == NULL)
    {
        return;
    }
    FREE_DEVICE(matrix->row_ptr);
    FREE_DEVICE(matrix->col_ind);
    FREE_DEVICE(matrix->row_ind);
    if (matrix->value_map == NULL) // a value map reads the values of another matrix
    {
        FREE_DEVICE(matrix->val);
    }
    FREE_DEVICE(matrix->value_map);
    free(matrix);
}

void batch_pdhg_solver_state_free(batch_pdhg_solver_state_t *state)
{
    if (state == NULL)
    {
        return;
    }
    CUDA_CHECK(cudaSetDevice(state->device));
    CUDA_CHECK(cudaStreamSynchronize(state->stream));
    batch_release_graphs(state);
    batch_infeasibility_context_destroy(state->infeas_ctx);
    batch_spmm_ctx_destroy(state->spmm_ctx);

    free_csr_matrix(state->constraint_matrix);
    free_csr_matrix(state->constraint_matrix_t);

    FREE_DEVICE(state->variable_lower_bound);
    FREE_DEVICE(state->variable_upper_bound);
    FREE_DEVICE(state->objective_vector);
    FREE_DEVICE(state->constraint_lower_bound);
    FREE_DEVICE(state->constraint_upper_bound);
    FREE_DEVICE(state->initial_primal_solution);
    FREE_DEVICE(state->current_primal_solution);
    FREE_DEVICE(state->pdhg_primal_solution);
    FREE_DEVICE(state->reflected_primal_solution);
    FREE_DEVICE(state->dual_product);
    FREE_DEVICE(state->initial_dual_solution);
    FREE_DEVICE(state->current_dual_solution);
    FREE_DEVICE(state->pdhg_dual_solution);
    FREE_DEVICE(state->reflected_dual_solution);
    FREE_DEVICE(state->primal_product);
    FREE_DEVICE(state->dual_slack);
    FREE_DEVICE(state->d_primal_step_size);
    FREE_DEVICE(state->d_dual_step_size);
    FREE_DEVICE(state->d_inner_count);
    FREE_DEVICE(state->constraint_rescaling);
    FREE_DEVICE(state->variable_rescaling);
    FREE_DEVICE(state->d_constraint_bound_rescaling);
    FREE_DEVICE(state->d_objective_vector_rescaling);
    FREE_DEVICE(state->d_restart_mask);
    FREE_DEVICE(state->reduce_partial);
    FREE_DEVICE(state->reduce_result);
    FREE_DEVICE(state->layout_buffer);
    FREE_DEVICE(state->delta_dual_solution);
    FREE_DEVICE(state->delta_dual_product);
    FREE_DEVICE(state->scalars_d);
    FREE_DEVICE(state->d_active);
    if (state->reduce_result_h)
    {
        CUDA_CHECK(cudaFreeHost(state->reduce_result_h));
    }
    if (state->scalars_h)
    {
        CUDA_CHECK(cudaFreeHost(state->scalars_h));
    }

    free(state->objective_vector_norm);
    free(state->constraint_bound_norm);
    free(state->primal_weight);
    free(state->step_size);
    free(state->base_step_size);
    free(state->max_singular_value);
    free(state->constraint_bound_rescaling);
    free(state->objective_vector_rescaling);
    free(state->absolute_primal_residual);
    free(state->relative_primal_residual);
    free(state->absolute_dual_residual);
    free(state->relative_dual_residual);
    free(state->primal_objective_value);
    free(state->dual_objective_value);
    free(state->objective_gap);
    free(state->relative_objective_gap);
    free(state->fixed_point_error);
    free(state->initial_fixed_point_error);
    free(state->last_trial_fixed_point_error);
    free(state->primal_weight_error_sum);
    free(state->primal_weight_last_error);
    free(state->best_primal_weight);
    free(state->initial_primal_weight);
    free(state->best_primal_dual_residual_gap);
    free(state->max_primal_ray_infeasibility);
    free(state->primal_ray_linear_objective);
    free(state->primal_ray_certificate_error);
    free(state->max_dual_ray_infeasibility);
    free(state->dual_ray_objective);
    free(state->dual_ray_certificate_error);
    free(state->inner_count);
    free(state->restart_count);
    free(state->iteration_count);
    free(state->termination_reason);
    free(state->restart_mask);
    free(state->active);

    CUBLAS_CHECK(cublasDestroy(state->blas_handle));
    CUSPARSE_CHECK(cusparseDestroy(state->sparse_handle));
    CUDA_CHECK(cudaStreamDestroy(state->stream));
    free(state);
}

static void compute_next_primal_solution(batch_pdhg_solver_state_t *state,
                                         const int k_offset,
                                         const double reflection_coefficient,
                                         bool is_major)
{
    const int n = state->num_variables * state->batch_size;
    if (state->spmm_backend == BATCH_SPMM_CUSPARSE)
    {
        batch_spmm_ATx(state->sparse_handle, state->spmm_ctx, state->current_dual_solution, state->dual_product);

        if (is_major)
        {
            compute_next_primal_solution_major_kernel<<<state->num_blocks_primal_batch,
                                                        THREADS_PER_BLOCK,
                                                        0,
                                                        state->stream>>>(state->current_primal_solution,
                                                                         state->pdhg_primal_solution,
                                                                         state->reflected_primal_solution,
                                                                         state->initial_primal_solution,
                                                                         state->dual_product,
                                                                         batch_variable_data(state),
                                                                         n,
                                                                         state->batch_size,
                                                                         state->d_active,
                                                                         state->d_primal_step_size,
                                                                         state->dual_slack,
                                                                         state->d_inner_count,
                                                                         k_offset,
                                                                         reflection_coefficient);
        }
        else
        {
            compute_next_primal_solution_kernel<<<state->num_blocks_primal_batch,
                                                  THREADS_PER_BLOCK,
                                                  0,
                                                  state->stream>>>(state->current_primal_solution,
                                                                   state->reflected_primal_solution,
                                                                   state->initial_primal_solution,
                                                                   state->dual_product,
                                                                   batch_variable_data(state),
                                                                   n,
                                                                   state->batch_size,
                                                                   state->d_active,
                                                                   state->d_primal_step_size,
                                                                   state->d_inner_count,
                                                                   k_offset,
                                                                   reflection_coefficient);
        }
    }
    else
    {
        const cu_sparse_matrix_csr_t *AT = state->constraint_matrix_t;
        if (is_major)
        {
            compute_next_primal_solution_fused_major_kernel<<<batch_grid(state->num_variables, state->batch_size),
                                                              THREADS_PER_BLOCK,
                                                              0,
                                                              state->stream>>>(state->current_primal_solution,
                                                                               state->pdhg_primal_solution,
                                                                               state->reflected_primal_solution,
                                                                               state->initial_primal_solution,
                                                                               state->current_dual_solution,
                                                                               AT->row_ptr,
                                                                               AT->col_ind,
                                                                               AT->val,
                                                                               AT->value_map,
                                                                               AT->value_columns,
                                                                               batch_variable_data(state),
                                                                               state->num_variables,
                                                                               state->batch_size,
                                                                               state->d_active,
                                                                               state->d_primal_step_size,
                                                                               state->dual_slack,
                                                                               state->d_inner_count,
                                                                               k_offset,
                                                                               reflection_coefficient);
        }
        else
        {
            compute_next_primal_solution_fused_kernel<<<batch_grid(state->num_variables, state->batch_size),
                                                        THREADS_PER_BLOCK,
                                                        0,
                                                        state->stream>>>(state->current_primal_solution,
                                                                         state->reflected_primal_solution,
                                                                         state->initial_primal_solution,
                                                                         state->current_dual_solution,
                                                                         AT->row_ptr,
                                                                         AT->col_ind,
                                                                         AT->val,
                                                                         AT->value_map,
                                                                         AT->value_columns,
                                                                         batch_variable_data(state),
                                                                         state->num_variables,
                                                                         state->batch_size,
                                                                         state->d_active,
                                                                         state->d_primal_step_size,
                                                                         state->d_inner_count,
                                                                         k_offset,
                                                                         reflection_coefficient);
        }
    }
}

static void compute_next_dual_solution(batch_pdhg_solver_state_t *state,
                                       const int k_offset,
                                       const double reflection_coefficient,
                                       bool is_major)
{
    const int n = state->num_constraints * state->batch_size;
    if (state->spmm_backend == BATCH_SPMM_CUSPARSE)
    {
        batch_spmm_Ax(state->sparse_handle, state->spmm_ctx, state->reflected_primal_solution, state->primal_product);

        if (is_major)
        {
            compute_next_dual_solution_major_kernel<<<state->num_blocks_dual_batch,
                                                      THREADS_PER_BLOCK,
                                                      0,
                                                      state->stream>>>(state->current_dual_solution,
                                                                       state->pdhg_dual_solution,
                                                                       state->reflected_dual_solution,
                                                                       state->initial_dual_solution,
                                                                       state->primal_product,
                                                                       batch_constraint_data(state),
                                                                       n,
                                                                       state->batch_size,
                                                                       state->d_active,
                                                                       state->d_dual_step_size,
                                                                       state->d_inner_count,
                                                                       k_offset,
                                                                       reflection_coefficient);
        }
        else
        {
            compute_next_dual_solution_kernel<<<state->num_blocks_dual_batch, THREADS_PER_BLOCK, 0, state->stream>>>(
                state->current_dual_solution,
                state->initial_dual_solution,
                state->primal_product,
                batch_constraint_data(state),
                n,
                state->batch_size,
                state->d_active,
                state->d_dual_step_size,
                state->d_inner_count,
                k_offset,
                reflection_coefficient);
        }
    }
    else
    {
        const cu_sparse_matrix_csr_t *A = state->constraint_matrix;
        if (is_major)
        {
            compute_next_dual_solution_fused_major_kernel<<<batch_grid(state->num_constraints, state->batch_size),
                                                            THREADS_PER_BLOCK,
                                                            0,
                                                            state->stream>>>(state->current_dual_solution,
                                                                             state->pdhg_dual_solution,
                                                                             state->reflected_dual_solution,
                                                                             state->initial_dual_solution,
                                                                             state->reflected_primal_solution,
                                                                             A->row_ptr,
                                                                             A->col_ind,
                                                                             A->val,
                                                                             A->value_map,
                                                                             A->value_columns,
                                                                             batch_constraint_data(state),
                                                                             state->num_constraints,
                                                                             state->batch_size,
                                                                             state->d_active,
                                                                             state->d_dual_step_size,
                                                                             state->d_inner_count,
                                                                             k_offset,
                                                                             reflection_coefficient);
        }
        else
        {
            compute_next_dual_solution_fused_kernel<<<batch_grid(state->num_constraints, state->batch_size),
                                                      THREADS_PER_BLOCK,
                                                      0,
                                                      state->stream>>>(state->current_dual_solution,
                                                                       state->initial_dual_solution,
                                                                       state->reflected_primal_solution,
                                                                       A->row_ptr,
                                                                       A->col_ind,
                                                                       A->val,
                                                                       A->value_map,
                                                                       A->value_columns,
                                                                       batch_constraint_data(state),
                                                                       state->num_constraints,
                                                                       state->batch_size,
                                                                       state->d_active,
                                                                       state->d_dual_step_size,
                                                                       state->d_inner_count,
                                                                       k_offset,
                                                                       reflection_coefficient);
        }
    }
}

__global__ void build_row_ind(const int *__restrict__ row_ptr, int num_rows, int *__restrict__ row_ind)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= num_rows)
        return;

    int s = row_ptr[i];
    int e = row_ptr[i + 1];

    for (int k = s; k < e; ++k)
    {
        row_ind[k] = i;
    }
}

// sum of squares and largest absolute value of every column
__global__ void compute_objective_norm_kernel(const double *__restrict__ objective,
                                              int num_variables,
                                              int columns,
                                              double *__restrict__ partial)
{
    __shared__ double shared[REDUCE_BLOCK_Y][REDUCE_BLOCK_X];
    int b = blockIdx.x * REDUCE_BLOCK_X + threadIdx.x;
    double sum_sq = 0.0, max_abs = 0.0;
    if (b < columns)
    {
        for (int row = blockIdx.y * REDUCE_BLOCK_Y + threadIdx.y; row < num_variables;
             row += gridDim.y * REDUCE_BLOCK_Y)
        {
            double v = objective[row * columns + b];
            sum_sq += v * v;
            max_abs = fmax(max_abs, fabs(v));
        }
    }
    sum_sq = block_reduce_rows_sum(sum_sq, shared);
    max_abs = block_reduce_rows_max(max_abs, shared);
    if (threadIdx.y == 0 && b < columns)
    {
        partial[(blockIdx.y * 2 + 0) * columns + b] = sum_sq;
        partial[(blockIdx.y * 2 + 1) * columns + b] = max_abs;
    }
}

// the same for the constraint bounds (cuPDLPx constraint_bound_norm)
__global__ void compute_constraint_bound_norm_kernel(const double *__restrict__ constraint_lower,
                                                     const double *__restrict__ constraint_upper,
                                                     int num_constraints,
                                                     int columns,
                                                     double *__restrict__ partial)
{
    __shared__ double shared[REDUCE_BLOCK_Y][REDUCE_BLOCK_X];
    int b = blockIdx.x * REDUCE_BLOCK_X + threadIdx.x;
    double sum_sq = 0.0, max_abs = 0.0;
    if (b < columns)
    {
        for (int row = blockIdx.y * REDUCE_BLOCK_Y + threadIdx.y; row < num_constraints;
             row += gridDim.y * REDUCE_BLOCK_Y)
        {
            double lower = constraint_lower[row * columns + b];
            double upper = constraint_upper[row * columns + b];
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
        }
    }
    sum_sq = block_reduce_rows_sum(sum_sq, shared);
    max_abs = block_reduce_rows_max(max_abs, shared);
    if (threadIdx.y == 0 && b < columns)
    {
        partial[(blockIdx.y * 2 + 0) * columns + b] = sum_sq;
        partial[(blockIdx.y * 2 + 1) * columns + b] = max_abs;
    }
}

__global__ void fill_positions_kernel(double *__restrict__ positions, int nnz)
{
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p < nnz)
        positions[p] = (double)p;
}

// the positions carried by the transpose, as the value map of A^T
__global__ void positions_to_map_kernel(const double *__restrict__ positions, int nnz, int *__restrict__ map)
{
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p < nnz)
        map[p] = (int)positions[p];
}

// count instances of an instance-major chunk into the batch layout
__global__ void matrix_values_to_batch_layout_kernel(
    const double *__restrict__ chunk, int nnz, int first, int count, int batch_size, double *__restrict__ values)
{
    long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (long long)nnz * count)
        return;
    long long p = t / count;
    int c = (int)(t - p * count);
    values[p * batch_size + first + c] = chunk[(long long)c * nnz + p];
}

__global__ void
gather_values_kernel(const double *__restrict__ values, const int *__restrict__ map, int nnz, double *__restrict__ out)
{
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p < nnz)
        out[p] = values[map[p]];
}

// The CSR structure of A^T and its value map, from csr2csc of the positions 0 .. nnz - 1 of A.
static void transpose_matrix_structure(batch_pdhg_solver_state_t *state)
{
    cu_sparse_matrix_csr_t *A = state->constraint_matrix, *AT = state->constraint_matrix_t;
    const int nnz = A->num_nonzeros;
    double *positions = NULL, *transposed = NULL;
    CUDA_CHECK(cudaMalloc(&positions, nnz * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&transposed, nnz * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&AT->row_ptr, (A->num_cols + 1) * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&AT->col_ind, nnz * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&AT->value_map, nnz * sizeof(int)));
    fill_positions_kernel<<<state->num_blocks_nnz, THREADS_PER_BLOCK, 0, state->stream>>>(positions, nnz);
    CUDA_CHECK(cudaGetLastError());

    size_t buffer_size = 0;
    void *buffer = NULL;
    CUSPARSE_CHECK(cusparseCsr2cscEx2_bufferSize(state->sparse_handle,
                                                 A->num_rows,
                                                 A->num_cols,
                                                 nnz,
                                                 positions,
                                                 A->row_ptr,
                                                 A->col_ind,
                                                 transposed,
                                                 AT->row_ptr,
                                                 AT->col_ind,
                                                 CUDA_R_64F,
                                                 CUSPARSE_ACTION_NUMERIC,
                                                 CUSPARSE_INDEX_BASE_ZERO,
                                                 CUSPARSE_CSR2CSC_ALG_DEFAULT,
                                                 &buffer_size));
    CUDA_CHECK(cudaMalloc(&buffer, buffer_size > 0 ? buffer_size : 16));
    CUSPARSE_CHECK(cusparseCsr2cscEx2(state->sparse_handle,
                                      A->num_rows,
                                      A->num_cols,
                                      nnz,
                                      positions,
                                      A->row_ptr,
                                      A->col_ind,
                                      transposed,
                                      AT->row_ptr,
                                      AT->col_ind,
                                      CUDA_R_64F,
                                      CUSPARSE_ACTION_NUMERIC,
                                      CUSPARSE_INDEX_BASE_ZERO,
                                      CUSPARSE_CSR2CSC_ALG_DEFAULT,
                                      buffer));
    positions_to_map_kernel<<<state->num_blocks_nnz, THREADS_PER_BLOCK, 0, state->stream>>>(
        transposed, nnz, AT->value_map);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaStreamSynchronize(state->stream));
    CUDA_CHECK(cudaFree(buffer));
    CUDA_CHECK(cudaFree(positions));
    CUDA_CHECK(cudaFree(transposed));
}

// The matrix values with matrix_columns columns; per-instance values through a staging buffer.
static void copy_matrix_values(batch_pdhg_solver_state_t *state, const double *host_values, double **values)
{
    const int nnz = state->constraint_matrix->num_nonzeros;
    const int columns = state->matrix_columns;
    CUDA_CHECK(cudaMalloc(values, (size_t)nnz * columns * sizeof(double)));
    if (columns == 1)
    {
        CUDA_CHECK(cudaMemcpy(*values, host_values, nnz * sizeof(double), cudaMemcpyHostToDevice));
        return;
    }
    // staging of at most 32 MB, at least one instance
    int chunk = (int)(((size_t)32 << 20) / ((size_t)nnz * sizeof(double)));
    if (chunk < 1)
        chunk = 1;
    if (chunk > columns)
        chunk = columns;
    double *staging = NULL;
    CUDA_CHECK(cudaMalloc(&staging, (size_t)nnz * chunk * sizeof(double)));
    for (int first = 0; first < columns; first += chunk)
    {
        int count = columns - first < chunk ? columns - first : chunk;
        CUDA_CHECK(cudaMemcpyAsync(staging,
                                   host_values + (size_t)first * nnz,
                                   (size_t)nnz * count * sizeof(double),
                                   cudaMemcpyHostToDevice,
                                   state->stream));
        matrix_values_to_batch_layout_kernel<<<batch_num_blocks((long long)nnz * count),
                                               THREADS_PER_BLOCK,
                                               0,
                                               state->stream>>>(staging, nnz, first, count, columns, *values);
        CUDA_CHECK(cudaGetLastError());
    }
    CUDA_CHECK(cudaStreamSynchronize(state->stream));
    CUDA_CHECK(cudaFree(staging));
}

__global__ void compute_next_primal_solution_kernel(double *__restrict__ current_primal,
                                                    double *__restrict__ reflected_primal,
                                                    const double *__restrict__ initial_primal,
                                                    const double *__restrict__ dual_product,
                                                    batch_variable_data_t vars,
                                                    int n,
                                                    int batch_size,
                                                    const unsigned char *__restrict__ d_active,
                                                    const double *__restrict__ d_step_size,
                                                    const int *__restrict__ d_base_count,
                                                    int k_offset,
                                                    double reflection_coeff)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
    {
        int row = i / batch_size;
        int b = i - row * batch_size;
        if (!d_active[b])
            return;
        double c, lb, ub;
        variable_data_at(&vars, row, b, &c, &lb, &ub);
        double step_size = d_step_size[b];
        int current_k = d_base_count[b] + k_offset;
        double weight = (double)(current_k) / (double)(current_k + 1);
        double temp = current_primal[i] - step_size * (c - dual_product[i]);
        double temp_proj = fmax(lb, fmin(temp, ub));
        reflected_primal[i] = 2.0 * temp_proj - current_primal[i];
        double reflected = reflection_coeff * reflected_primal[i] + (1.0 - reflection_coeff) * current_primal[i];
        current_primal[i] = weight * reflected + (1.0 - weight) * initial_primal[i];
    }
}

__global__ void compute_next_primal_solution_major_kernel(double *__restrict__ current_primal,
                                                          double *__restrict__ pdhg_primal,
                                                          double *__restrict__ reflected_primal,
                                                          const double *__restrict__ initial_primal,
                                                          const double *__restrict__ dual_product,
                                                          batch_variable_data_t vars,
                                                          int n,
                                                          int batch_size,
                                                          const unsigned char *__restrict__ d_active,
                                                          const double *__restrict__ d_step_size,
                                                          double *__restrict__ dual_slack,
                                                          const int *__restrict__ d_base_count,
                                                          int k_offset,
                                                          double reflection_coeff)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
    {
        int row = i / batch_size;
        int b = i - row * batch_size;
        if (!d_active[b])
            return;
        double c, lb, ub;
        variable_data_at(&vars, row, b, &c, &lb, &ub);
        double step_size = d_step_size[b];
        int current_k = d_base_count[b] + k_offset;
        double weight = (double)(current_k) / (double)(current_k + 1);
        double temp = current_primal[i] - step_size * (c - dual_product[i]);
        pdhg_primal[i] = fmax(lb, fmin(temp, ub));
        dual_slack[i] = (pdhg_primal[i] - temp) / step_size;
        reflected_primal[i] = 2.0 * pdhg_primal[i] - current_primal[i];
        double reflected = reflection_coeff * reflected_primal[i] + (1.0 - reflection_coeff) * current_primal[i];
        current_primal[i] = weight * reflected + (1.0 - weight) * initial_primal[i];
    }
}

__global__ void compute_next_dual_solution_kernel(double *__restrict__ current_dual,
                                                  const double *__restrict__ initial_dual,
                                                  const double *__restrict__ primal_product,
                                                  batch_constraint_data_t cons,
                                                  int n,
                                                  int batch_size,
                                                  const unsigned char *__restrict__ d_active,
                                                  const double *__restrict__ d_step_size,
                                                  const int *__restrict__ d_base_count,
                                                  int k_offset,
                                                  double reflection_coeff)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
    {
        int row = i / batch_size;
        int b = i - row * batch_size;
        if (!d_active[b])
            return;
        double step_size = d_step_size[b];
        int current_k = d_base_count[b] + k_offset;
        double weight = (double)(current_k) / (double)(current_k + 1);
        double temp = current_dual[i] / step_size - primal_product[i];
        double lb, ub;
        constraint_data_at(&cons, row, b, &lb, &ub);
        double temp_proj = fmax(-ub, fmin(temp, -lb));
        double reflected = reflection_coeff * (2.0 * (temp - temp_proj) * step_size - current_dual[i]) +
            (1.0 - reflection_coeff) * current_dual[i];
        current_dual[i] = weight * reflected + (1.0 - weight) * initial_dual[i];
    }
}

__global__ void compute_next_dual_solution_major_kernel(double *__restrict__ current_dual,
                                                        double *__restrict__ pdhg_dual,
                                                        double *__restrict__ reflected_dual,
                                                        const double *__restrict__ initial_dual,
                                                        const double *__restrict__ primal_product,
                                                        batch_constraint_data_t cons,
                                                        int n,
                                                        int batch_size,
                                                        const unsigned char *__restrict__ d_active,
                                                        const double *__restrict__ d_step_size,
                                                        const int *__restrict__ d_base_count,
                                                        int k_offset,
                                                        double reflection_coeff)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
    {
        int row = i / batch_size;
        int b = i - row * batch_size;
        if (!d_active[b])
            return;
        double step_size = d_step_size[b];
        int current_k = d_base_count[b] + k_offset;
        double weight = (double)(current_k) / (double)(current_k + 1);
        double temp = current_dual[i] / step_size - primal_product[i];
        double lb, ub;
        constraint_data_at(&cons, row, b, &lb, &ub);
        double temp_proj = fmax(-ub, fmin(temp, -lb));
        pdhg_dual[i] = (temp - temp_proj) * step_size;
        reflected_dual[i] = 2.0 * pdhg_dual[i] - current_dual[i];
        double reflected = reflection_coeff * reflected_dual[i] + (1.0 - reflection_coeff) * current_dual[i];
        current_dual[i] = weight * reflected + (1.0 - weight) * initial_dual[i];
    }
}

__global__ void compute_next_primal_solution_fused_kernel(double *__restrict__ current_primal,
                                                          double *__restrict__ reflected_primal,
                                                          const double *__restrict__ initial_primal,
                                                          const double *__restrict__ current_dual,
                                                          const int *__restrict__ AT_row_ptr,
                                                          const int *__restrict__ AT_col_ind,
                                                          const double *__restrict__ AT_val,
                                                          const int *__restrict__ AT_value_map,
                                                          int value_columns,
                                                          batch_variable_data_t vars,
                                                          int num_rows,
                                                          int batch_size,
                                                          const unsigned char *__restrict__ d_active,
                                                          const double *__restrict__ d_step_size,
                                                          const int *__restrict__ d_base_count,
                                                          int k_offset,
                                                          double reflection_coeff)
{
    int row, b, i;
    if (batch_entry(num_rows, batch_size, &row, &b, &i))
    {
        if (!d_active[b])
            return;
        double c, lb, ub;
        variable_data_at(&vars, row, b, &c, &lb, &ub);
        double dual_product = batch_csr_row_dot(
            AT_row_ptr, AT_col_ind, AT_val, AT_value_map, value_columns, current_dual, row, b, batch_size, b);
        double step_size = d_step_size[b];
        int current_k = d_base_count[b] + k_offset;
        double weight = (double)(current_k) / (double)(current_k + 1);
        double temp = current_primal[i] - step_size * (c - dual_product);
        double temp_proj = fmax(lb, fmin(temp, ub));
        reflected_primal[i] = 2.0 * temp_proj - current_primal[i];
        double reflected = reflection_coeff * reflected_primal[i] + (1.0 - reflection_coeff) * current_primal[i];
        current_primal[i] = weight * reflected + (1.0 - weight) * initial_primal[i];
    }
}

__global__ void compute_next_primal_solution_fused_major_kernel(double *__restrict__ current_primal,
                                                                double *__restrict__ pdhg_primal,
                                                                double *__restrict__ reflected_primal,
                                                                const double *__restrict__ initial_primal,
                                                                const double *__restrict__ current_dual,
                                                                const int *__restrict__ AT_row_ptr,
                                                                const int *__restrict__ AT_col_ind,
                                                                const double *__restrict__ AT_val,
                                                                const int *__restrict__ AT_value_map,
                                                                int value_columns,
                                                                batch_variable_data_t vars,
                                                                int num_rows,
                                                                int batch_size,
                                                                const unsigned char *__restrict__ d_active,
                                                                const double *__restrict__ d_step_size,
                                                                double *__restrict__ dual_slack,
                                                                const int *__restrict__ d_base_count,
                                                                int k_offset,
                                                                double reflection_coeff)
{
    int row, b, i;
    if (batch_entry(num_rows, batch_size, &row, &b, &i))
    {
        if (!d_active[b])
            return;
        double c, lb, ub;
        variable_data_at(&vars, row, b, &c, &lb, &ub);
        double dual_product = batch_csr_row_dot(
            AT_row_ptr, AT_col_ind, AT_val, AT_value_map, value_columns, current_dual, row, b, batch_size, b);
        double step_size = d_step_size[b];
        int current_k = d_base_count[b] + k_offset;
        double weight = (double)(current_k) / (double)(current_k + 1);
        double temp = current_primal[i] - step_size * (c - dual_product);
        pdhg_primal[i] = fmax(lb, fmin(temp, ub));
        dual_slack[i] = (pdhg_primal[i] - temp) / step_size;
        reflected_primal[i] = 2.0 * pdhg_primal[i] - current_primal[i];
        double reflected = reflection_coeff * reflected_primal[i] + (1.0 - reflection_coeff) * current_primal[i];
        current_primal[i] = weight * reflected + (1.0 - weight) * initial_primal[i];
    }
}

__global__ void compute_next_dual_solution_fused_kernel(double *__restrict__ current_dual,
                                                        const double *__restrict__ initial_dual,
                                                        const double *__restrict__ reflected_primal,
                                                        const int *__restrict__ A_row_ptr,
                                                        const int *__restrict__ A_col_ind,
                                                        const double *__restrict__ A_val,
                                                        const int *__restrict__ A_value_map,
                                                        int value_columns,
                                                        batch_constraint_data_t cons,
                                                        int num_rows,
                                                        int batch_size,
                                                        const unsigned char *__restrict__ d_active,
                                                        const double *__restrict__ d_step_size,
                                                        const int *__restrict__ d_base_count,
                                                        int k_offset,
                                                        double reflection_coeff)
{
    int row, b, i;
    if (batch_entry(num_rows, batch_size, &row, &b, &i))
    {
        if (!d_active[b])
            return;
        double primal_product = batch_csr_row_dot(
            A_row_ptr, A_col_ind, A_val, A_value_map, value_columns, reflected_primal, row, b, batch_size, b);
        double step_size = d_step_size[b];
        int current_k = d_base_count[b] + k_offset;
        double weight = (double)(current_k) / (double)(current_k + 1);
        double temp = current_dual[i] / step_size - primal_product;
        double lb, ub;
        constraint_data_at(&cons, row, b, &lb, &ub);
        double temp_proj = fmax(-ub, fmin(temp, -lb));
        double reflected = reflection_coeff * (2.0 * (temp - temp_proj) * step_size - current_dual[i]) +
            (1.0 - reflection_coeff) * current_dual[i];
        current_dual[i] = weight * reflected + (1.0 - weight) * initial_dual[i];
    }
}

__global__ void compute_next_dual_solution_fused_major_kernel(double *__restrict__ current_dual,
                                                              double *__restrict__ pdhg_dual,
                                                              double *__restrict__ reflected_dual,
                                                              const double *__restrict__ initial_dual,
                                                              const double *__restrict__ reflected_primal,
                                                              const int *__restrict__ A_row_ptr,
                                                              const int *__restrict__ A_col_ind,
                                                              const double *__restrict__ A_val,
                                                              const int *__restrict__ A_value_map,
                                                              int value_columns,
                                                              batch_constraint_data_t cons,
                                                              int num_rows,
                                                              int batch_size,
                                                              const unsigned char *__restrict__ d_active,
                                                              const double *__restrict__ d_step_size,
                                                              const int *__restrict__ d_base_count,
                                                              int k_offset,
                                                              double reflection_coeff)
{
    int row, b, i;
    if (batch_entry(num_rows, batch_size, &row, &b, &i))
    {
        if (!d_active[b])
            return;
        double primal_product = batch_csr_row_dot(
            A_row_ptr, A_col_ind, A_val, A_value_map, value_columns, reflected_primal, row, b, batch_size, b);
        double step_size = d_step_size[b];
        int current_k = d_base_count[b] + k_offset;
        double weight = (double)(current_k) / (double)(current_k + 1);
        double temp = current_dual[i] / step_size - primal_product;
        double lb, ub;
        constraint_data_at(&cons, row, b, &lb, &ub);
        double temp_proj = fmax(-ub, fmin(temp, -lb));
        pdhg_dual[i] = (temp - temp_proj) * step_size;
        reflected_dual[i] = 2.0 * pdhg_dual[i] - current_dual[i];
        double reflected = reflection_coeff * reflected_dual[i] + (1.0 - reflection_coeff) * current_dual[i];
        current_dual[i] = weight * reflected + (1.0 - weight) * initial_dual[i];
    }
}

__global__ void add_inner_count_kernel(int *__restrict__ d_inner_count, int batch_size, int count)
{
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b < batch_size)
        d_inner_count[b] += count;
}

__global__ void perform_restart_kernel(double *__restrict__ current_solution,
                                       double *__restrict__ initial_solution,
                                       const double *__restrict__ pdhg_solution,
                                       const unsigned char *__restrict__ restart_mask,
                                       int n,
                                       int batch_size)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && restart_mask[i % batch_size])
    {
        current_solution[i] = pdhg_solution[i];
        initial_solution[i] = pdhg_solution[i];
    }
}

__global__ void reset_inner_count_kernel(int *__restrict__ d_inner_count,
                                         const unsigned char *__restrict__ restart_mask,
                                         int batch_size)
{
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b < batch_size && restart_mask[b])
        d_inner_count[b] = 0;
}

// cuPDLPx rescale_solution_kernel, written to the instance-major layout
__global__ void rescale_solution_kernel(const double *__restrict__ solution,
                                        const double *__restrict__ row_rescaling,
                                        int rescaling_columns,
                                        const double *__restrict__ instance_rescaling,
                                        int num_rows,
                                        int batch_size,
                                        double *__restrict__ output)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < num_rows * batch_size)
    {
        int row = i / batch_size;
        int b = i - row * batch_size;
        output[b * num_rows + row] =
            solution[i] / batch_value_at(row_rescaling, rescaling_columns, row, b) / instance_rescaling[b];
    }
}

// cuPDLPx compute_and_rescale_reduced_cost_kernel, written to the instance-major layout
__global__ void compute_and_rescale_reduced_cost_kernel(double *__restrict__ reduced_cost,
                                                        batch_variable_data_t vars,
                                                        const double *__restrict__ dual_product,
                                                        const double *__restrict__ variable_rescaling,
                                                        int rescaling_columns,
                                                        const double *__restrict__ objective_vector_rescaling,
                                                        int n_vars,
                                                        int batch_size)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n_vars * batch_size)
    {
        int j = i / batch_size;
        int b = i - j * batch_size;
        double c, lb, ub;
        variable_data_at(&vars, j, b, &c, &lb, &ub);
        double rc = (c - dual_product[i]) * batch_value_at(variable_rescaling, rescaling_columns, j, b) /
            objective_vector_rescaling[b];

        if (!isfinite(lb))
        {
            rc = fmin(rc, 0.0);
        }
        if (!isfinite(ub))
        {
            rc = fmax(rc, 0.0);
        }
        reduced_cost[b * n_vars + j] = rc;
    }
}
