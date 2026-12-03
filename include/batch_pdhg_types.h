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

// Types of batchPDHG, modified from cuPDLPx include/cupdlpx_types.h.

#pragma once

#include <stdbool.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C"
{
#endif

    typedef enum
    {
        BATCH_TERMINATION_REASON_UNSPECIFIED,
        BATCH_TERMINATION_REASON_OPTIMAL,
        BATCH_TERMINATION_REASON_PRIMAL_INFEASIBLE,
        BATCH_TERMINATION_REASON_DUAL_INFEASIBLE,
        BATCH_TERMINATION_REASON_INFEASIBLE_OR_UNBOUNDED,
        BATCH_TERMINATION_REASON_TIME_LIMIT,
        BATCH_TERMINATION_REASON_ITERATION_LIMIT
    } batch_termination_reason_t;

    typedef enum
    {
        BATCH_NORM_TYPE_L2 = 0,
        BATCH_NORM_TYPE_L_INF = 1
    } batch_norm_type_t;

    typedef enum
    {
        // products inside the update kernels
        BATCH_SPMM_FUSED = 0,
        // cuSPARSE products, then the update kernels
        BATCH_SPMM_CUSPARSE = 1
    } batch_spmm_backend_t;

    // How the setup bounds the largest singular value of the rescaled matrices.
    typedef enum
    {
        // power iteration (cuPDLPx)
        BATCH_SV_POWER_ITERATION = 0,
        // 1, the bound of Pock-Chambolle scaling with alpha in [0, 2]
        BATCH_SV_POCK_CHAMBOLLE_BOUND = 1
    } batch_sv_estimate_t;

    // OFF and ON are cuPDLPx's false and true.
    typedef enum
    {
        BATCH_INFEASIBILITY_DETECTION_OFF = 0,
        // at every termination check (cuPDLPx)
        BATCH_INFEASIBILITY_DETECTION_ON = 1,
        // once, when a limit stops the loop
        BATCH_INFEASIBILITY_DETECTION_FINAL = 2
    } batch_infeasibility_detection_t;

    // batch_size LPs  min c_k^T x  s.t.  constraint_lower_bound_k <= A_k x <= constraint_upper_bound_k,
    // variable_lower_bound_k <= x <= variable_upper_bound_k. A per-instance vector of length len is
    // instance-major ([k * len + j]); a *_shared vector is one vector for all instances; NULL means c = 0
    // or no bound. A_k = A, or with constraint_matrix_per_instance the values of A_k on the common
    // pattern at [k * num_nonzeros + p].
    typedef struct
    {
        int num_variables;
        int num_constraints;
        int batch_size;

        const double *variable_lower_bound;
        const double *variable_upper_bound;
        const double *objective_vector;

        const int *constraint_matrix_row_pointers;
        const int *constraint_matrix_col_indices;
        const double *constraint_matrix_values;
        int constraint_matrix_num_nonzeros;
        bool constraint_matrix_per_instance;

        const double *constraint_lower_bound;
        const double *constraint_upper_bound;

        bool objective_vector_shared;
        bool variable_bounds_shared;
        bool constraint_bounds_shared;

        const double *primal_start; // batch_size * num_variables, NULL for zero
        const double *dual_start;   // batch_size * num_constraints, NULL for zero
    } batch_lp_problem_t;

    typedef struct
    {
        double artificial_restart_threshold;
        double sufficient_reduction_for_restart;
        double necessary_reduction_for_restart;
        double k_p;
        double k_i;
        double k_d;
        double i_smooth;
    } batch_restart_parameters_t;

    typedef struct
    {
        double eps_optimal_relative;
        double eps_feasible_relative;
        double eps_infeasible_relative;         // 0 disables the infeasibility detection
        double infeasible_ray_objective_margin; // objective margin of a ray, relative to its absolute terms
        double time_sec_limit;
        int iteration_limit;
    } batch_termination_criteria_t;

    typedef struct
    {
        int l_inf_ruiz_iterations;
        bool has_pock_chambolle_alpha;
        double pock_chambolle_alpha;
        bool bound_objective_rescaling;
        bool verbose;
        int termination_evaluation_frequency;
        int sv_max_iter;
        double sv_tol;
        batch_termination_criteria_t termination_criteria;
        batch_restart_parameters_t restart_params;
        double reflection_coefficient;
        batch_norm_type_t optimality_norm;
        batch_infeasibility_detection_t infeasibility_detection;
        int geometric_mean_iterations;

        int device;
        batch_spmm_backend_t spmm_backend;
        int cusparse_spmm_algorithm; // 0 default, 1 CSR_ALG1, 2 CSR_ALG2; cuSPARSE backend only
        bool use_cuda_graph;

        // > 0: the largest singular value of the rescaled matrices, e.g. batch_get_max_singular_value of
        // a state with the same matrix and scaling parameters; 0: sv_estimate
        double max_singular_value;
        batch_sv_estimate_t sv_estimate;
    } batch_pdhg_parameters_t;

    // Residuals of one instance at its PDHG point in the original space (cupdlpx_result_t).
    typedef struct
    {
        double absolute_primal_residual;
        double relative_primal_residual;
        double absolute_dual_residual;
        double relative_dual_residual;
        double primal_objective_value;
        double dual_objective_value;
        double objective_gap;
        double relative_objective_gap;
    } batch_residual_t;

    // The result of batch_solve_lp_problem: instance-major solutions, one statistic per instance.
    typedef struct
    {
        int num_variables;
        int num_constraints;
        int num_nonzeros;
        int batch_size;

        double *primal_solution; // batch_size * num_variables
        double *dual_solution;   // batch_size * num_constraints
        double *reduced_cost;    // batch_size * num_variables

        int total_count; // iterations of the batch
        double rescaling_time_sec;
        double cumulative_time_sec;

        int *iteration_count; // iterations of each instance when it terminated
        double *absolute_primal_residual;
        double *relative_primal_residual;
        double *absolute_dual_residual;
        double *relative_dual_residual;
        double *primal_objective_value;
        double *dual_objective_value;
        double *objective_gap;
        double *relative_objective_gap;
        // the best infeasibility ray of each instance at its last check, in original units
        double *max_primal_ray_infeasibility;
        double *max_dual_ray_infeasibility;
        double *primal_ray_linear_objective;
        double *dual_ray_objective;
        batch_termination_reason_t *termination_reason;
    } batch_result_t;

    typedef struct batch_pdhg_solver_state batch_pdhg_solver_state_t;

#ifdef __cplusplus
} // extern "C"
#endif
