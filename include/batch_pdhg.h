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

// batchPDHG: the PDHG of cuPDLPx for a batch of LPs with one sparsity pattern.

#pragma once

#include "batch_pdhg_types.h"

#ifdef __cplusplus
extern "C"
{
#endif

    // solve every LP of the batch (cuPDLPx solve_lp_problem)
    batch_result_t *batch_solve_lp_problem(const batch_lp_problem_t *problem, const batch_pdhg_parameters_t *params);

    // parameter
    void batch_set_default_parameters(batch_pdhg_parameters_t *params);

    /* Return 0 if params (the problem) are valid. Otherwise, return nonzero and write the
       first error to error_message when provided. */
    int
    batch_validate_parameters(const batch_pdhg_parameters_t *params, char *error_message, size_t error_message_size);
    int batch_validate_problem(const batch_lp_problem_t *problem, char *error_message, size_t error_message_size);

    // Copy the batch to the GPU, rescale it and estimate the step sizes; params may be NULL.
    // Returns NULL if the problem or the parameters are invalid.
    batch_pdhg_solver_state_t *batch_initialize_solver_state(const batch_lp_problem_t *problem,
                                                             const batch_pdhg_parameters_t *params);

    // Begin a solve from the current iterates; the primal weights and step sizes carry over.
    void batch_begin_solve(batch_pdhg_solver_state_t *state);

    // Continue the current solve by num_iterations iterations (whole windows), with the restarts and,
    // with check_termination, the termination checks. Returns the number of active instances.
    int batch_iterate(batch_pdhg_solver_state_t *state,
                      const batch_pdhg_parameters_t *params,
                      int num_iterations,
                      bool check_termination);

    // New constraint bounds in the original space (instance-major, or one vector if shared; NULL: no
    // bound), scaled as at the setup, then batch_begin_solve. Returns nonzero if a bound is NaN.
    int batch_update_constraint_bounds(batch_pdhg_solver_state_t *state,
                                       const double *lower,
                                       const double *upper,
                                       bool shared);

    // The same for the variable bounds. Returns nonzero if a bound is NaN.
    int batch_update_variable_bounds(batch_pdhg_solver_state_t *state,
                                     const double *lower,
                                     const double *upper,
                                     bool shared);

    // The same for the objective vector (NULL: c = 0). Returns nonzero if an entry is not finite.
    int batch_update_objective_vector(batch_pdhg_solver_state_t *state, const double *objective_vector, bool shared);

    // Start the next solve at the given points in the original space (instance-major; NULL keeps the
    // current point of that side), then batch_begin_solve. Returns nonzero if an entry is not finite.
    int batch_set_start(batch_pdhg_solver_state_t *state, const double *primal_start, const double *dual_start);

    // cuPDLPx optimize on the batch: batch_begin_solve, then batch_iterate with the termination
    // checks until every instance has stopped or a limit is reached.
    void batch_optimize(batch_pdhg_solver_state_t *state, const batch_pdhg_parameters_t *params);

    // Run num_iterations PDHG iterations as one CUDA graph; asynchronous.
    void batch_run_pdhg_iterations(batch_pdhg_solver_state_t *state, int num_iterations);

    // Restart the instances with restart_mask[k] != 0 (all if NULL) at their PDHG point.
    void batch_perform_restart(batch_pdhg_solver_state_t *state, const unsigned char *restart_mask);

    // primal step size step_size / primal_weight[k], dual step size step_size * primal_weight[k]
    void batch_set_primal_weight(batch_pdhg_solver_state_t *state, const double *primal_weight);

    // Restore the primal weights of the setup and clear the PID terms.
    void batch_reset_primal_weight(batch_pdhg_solver_state_t *state);

    void batch_get_primal_weight(const batch_pdhg_solver_state_t *state, double *primal_weight);

    // Residuals of every instance at its PDHG point; synchronizes.
    void batch_compute_residual(batch_pdhg_solver_state_t *state, batch_residual_t *residual);

    // The PDHG points in the original space, instance-major; either pointer may be NULL.
    void batch_get_solution(batch_pdhg_solver_state_t *state, double *primal_solution, double *dual_solution);

    // status after batch_optimize, batch_size entries each
    void batch_get_termination_reason(const batch_pdhg_solver_state_t *state, batch_termination_reason_t *reason);
    void batch_get_iteration_count(const batch_pdhg_solver_state_t *state, int *iteration_count);

    void batch_synchronize(batch_pdhg_solver_state_t *state);
    int batch_get_total_count(const batch_pdhg_solver_state_t *state);
    // With per-instance matrices the scalar getters return the smallest step size and the largest
    // singular value.
    double batch_get_step_size(const batch_pdhg_solver_state_t *state);
    double batch_get_max_singular_value(const batch_pdhg_solver_state_t *state);
    void batch_get_step_sizes(const batch_pdhg_solver_state_t *state, double *step_size);
    void batch_get_max_singular_values(const batch_pdhg_solver_state_t *state, double *max_singular_value);
    double batch_get_rescaling_time(const batch_pdhg_solver_state_t *state);

    const char *batch_termination_reason_to_string(batch_termination_reason_t reason);

    // number of CUDA devices, 0 without a usable driver
    int batch_get_device_count(void);

    void batch_pdhg_solver_state_free(batch_pdhg_solver_state_t *state);

    void batch_result_free(batch_result_t *result);

#ifdef __cplusplus
} // extern "C"
#endif
