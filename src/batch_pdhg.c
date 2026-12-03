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

// Checks of the parameters and the problem, modified from cuPDLPx src/cupdlpx.c.

#include "batch_pdhg.h"
#include "utils.h"

#include <limits.h>
#include <math.h>
#include <stdio.h>

/* The single authority on parameter ranges. Front ends only parse and convert
   types; every semantic check lives here. */
#define BATCH_CHECK(cond, ...)                                                                                         \
    do                                                                                                                 \
    {                                                                                                                  \
        if (!(cond))                                                                                                   \
        {                                                                                                              \
            if (error_message && error_message_size > 0)                                                               \
            {                                                                                                          \
                snprintf(error_message, error_message_size, __VA_ARGS__);                                              \
            }                                                                                                          \
            return 1;                                                                                                  \
        }                                                                                                              \
    } while (0)

int batch_validate_parameters(const batch_pdhg_parameters_t *p, char *error_message, size_t error_message_size)
{
    BATCH_CHECK(p != NULL, "params must not be NULL");
    BATCH_CHECK(p->termination_evaluation_frequency >= 3,
                "termination_evaluation_frequency must be >= 3 (got %d)",
                p->termination_evaluation_frequency);
    BATCH_CHECK(p->termination_criteria.iteration_limit >= 0,
                "iteration_limit must be nonnegative (got %d)",
                p->termination_criteria.iteration_limit);
    BATCH_CHECK(p->termination_criteria.eps_optimal_relative > 0.0,
                "eps_optimal_relative must be positive (got %g)",
                p->termination_criteria.eps_optimal_relative);
    BATCH_CHECK(p->termination_criteria.eps_feasible_relative > 0.0,
                "eps_feasible_relative must be positive (got %g)",
                p->termination_criteria.eps_feasible_relative);
    BATCH_CHECK(p->termination_criteria.eps_infeasible_relative >= 0.0,
                "eps_infeasible_relative must be nonnegative, 0 disables infeasibility detection (got %g)",
                p->termination_criteria.eps_infeasible_relative);
    BATCH_CHECK(p->termination_criteria.infeasible_ray_objective_margin >= 0.0,
                "infeasible_ray_objective_margin must be nonnegative, 0 is a plain sign test (got %g)",
                p->termination_criteria.infeasible_ray_objective_margin);
    BATCH_CHECK(p->termination_criteria.time_sec_limit >= 0.0,
                "time_sec_limit must be nonnegative (got %g)",
                p->termination_criteria.time_sec_limit);
    BATCH_CHECK(p->geometric_mean_iterations >= 0,
                "geometric_mean_iterations must be nonnegative (got %d)",
                p->geometric_mean_iterations);
    BATCH_CHECK(
        p->l_inf_ruiz_iterations >= 0, "l_inf_ruiz_iterations must be nonnegative (got %d)", p->l_inf_ruiz_iterations);
    BATCH_CHECK(p->sv_max_iter > 0, "sv_max_iter must be positive (got %d)", p->sv_max_iter);
    BATCH_CHECK(p->sv_tol > 0.0, "sv_tol must be positive (got %g)", p->sv_tol);
    BATCH_CHECK(isfinite(p->reflection_coefficient), "reflection_coefficient must be finite");
    BATCH_CHECK(p->optimality_norm == BATCH_NORM_TYPE_L2 || p->optimality_norm == BATCH_NORM_TYPE_L_INF,
                "unknown optimality_norm (%d)",
                (int)p->optimality_norm);
    BATCH_CHECK(p->infeasibility_detection == BATCH_INFEASIBILITY_DETECTION_OFF ||
                    p->infeasibility_detection == BATCH_INFEASIBILITY_DETECTION_ON ||
                    p->infeasibility_detection == BATCH_INFEASIBILITY_DETECTION_FINAL,
                "unknown infeasibility_detection (%d)",
                (int)p->infeasibility_detection);
    BATCH_CHECK(p->device >= 0, "device must be nonnegative (got %d)", p->device);
    BATCH_CHECK(p->spmm_backend == BATCH_SPMM_FUSED || p->spmm_backend == BATCH_SPMM_CUSPARSE,
                "unknown spmm_backend (%d)",
                (int)p->spmm_backend);
    BATCH_CHECK(p->cusparse_spmm_algorithm >= 0 && p->cusparse_spmm_algorithm <= 2,
                "cusparse_spmm_algorithm must be 0, 1 or 2 (got %d)",
                p->cusparse_spmm_algorithm);
    BATCH_CHECK(isfinite(p->max_singular_value) && p->max_singular_value >= 0.0,
                "max_singular_value must be finite and nonnegative, 0 runs the power iteration (got %g)",
                p->max_singular_value);
    BATCH_CHECK(p->sv_estimate == BATCH_SV_POWER_ITERATION || p->sv_estimate == BATCH_SV_POCK_CHAMBOLLE_BOUND,
                "sv_estimate must be BATCH_SV_POWER_ITERATION or BATCH_SV_POCK_CHAMBOLLE_BOUND (got %d)",
                (int)p->sv_estimate);
    BATCH_CHECK(p->sv_estimate != BATCH_SV_POCK_CHAMBOLLE_BOUND ||
                    (p->has_pock_chambolle_alpha && p->pock_chambolle_alpha >= 0.0 && p->pock_chambolle_alpha <= 2.0),
                "the Pock-Chambolle bound needs Pock-Chambolle scaling with alpha in [0, 2]");
    return 0;
}

int batch_validate_problem(const batch_lp_problem_t *prob, char *error_message, size_t error_message_size)
{
    BATCH_CHECK(prob != NULL, "problem must not be NULL");
    const int n = prob->num_variables;
    const int m = prob->num_constraints;
    const int nnz = prob->constraint_matrix_num_nonzeros;
    BATCH_CHECK(n > 0 && m > 0, "need at least one variable and one constraint (got n=%d, m=%d)", n, m);
    BATCH_CHECK(prob->batch_size > 0, "batch_size must be positive (got %d)", prob->batch_size);
    BATCH_CHECK((long long)n * prob->batch_size <= BATCH_MAX_ENTRIES &&
                    (long long)m * prob->batch_size <= BATCH_MAX_ENTRIES,
                "num_variables * batch_size and num_constraints * batch_size must be below %d",
                BATCH_MAX_ENTRIES);
    BATCH_CHECK(nnz > 0, "the constraint matrix must have nonzeros (got %d)", nnz);
    BATCH_CHECK(prob->constraint_matrix_row_pointers != NULL && prob->constraint_matrix_col_indices != NULL &&
                    prob->constraint_matrix_values != NULL,
                "constraint matrix arrays must not be NULL");
    BATCH_CHECK(prob->constraint_matrix_row_pointers[0] == 0 && prob->constraint_matrix_row_pointers[m] == nnz,
                "row pointers must start at 0 and end at num_nonzeros");
    for (int i = 0; i < m; ++i)
    {
        BATCH_CHECK(prob->constraint_matrix_row_pointers[i + 1] >= prob->constraint_matrix_row_pointers[i],
                    "row pointers must be nondecreasing (row %d)",
                    i);
    }
    for (int k = 0; k < nnz; ++k)
    {
        BATCH_CHECK(prob->constraint_matrix_col_indices[k] >= 0 && prob->constraint_matrix_col_indices[k] < n,
                    "column index out of range at nonzero %d",
                    k);
    }
    const int num_matrices = prob->constraint_matrix_per_instance ? prob->batch_size : 1;
    for (int b = 0; b < num_matrices; ++b)
    {
        const double *values = prob->constraint_matrix_values + (size_t)b * nnz;
        for (int k = 0; k < nnz; ++k)
        {
            BATCH_CHECK(isfinite(values[k]), "matrix value at nonzero %d of instance %d is not finite", k, b);
        }
    }
    return 0;
}
