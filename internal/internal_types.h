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

// Modified from cuPDLPx internal/internal_types.h. A per-instance vector of length len is a
// row-major len x batch_size matrix, entry (row, b) at row * batch_size + b. Data common to the
// instances have one column, read at batch_column(columns, b).

#pragma once

#include "batch_pdhg_types.h"

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cusparse.h>

#include <stdbool.h>

// val holds value_columns values per nonzero (1: shared, batch_size: per instance); a matrix
// with a value_map reads value_map[p] of another matrix (A^T of per-instance matrices).
typedef struct
{
    int num_rows;
    int num_cols;
    int num_nonzeros;
    int *row_ptr;
    int *col_ind;
    int *row_ind;
    double *val;
    int value_columns;
    int *value_map; // NULL: the matrix owns val
} cu_sparse_matrix_csr_t;

typedef enum
{
    SV_ESTIMATOR_CONVERGED = 0,  /* residual test passed */
    SV_ESTIMATOR_MAX_ITER = 2,   /* max_iterations exhausted without convergence */
    SV_ESTIMATOR_DEGENERATE = 3, /* zero or non-finite iterate; max_singular_value is 0.0 */
} sv_estimator_status_t;

// Scalars of a termination check (cuPDLPx device_scalars_t): row q of scalars_d holds scalar q of
// every instance. Name parts: res = residual, sq = sum of squares, max = infinity norm, dot =
// inner product.
typedef enum
{
    SCALAR_FIXED_POINT_DUAL_SQ = 0, // ||y - T(z)_y||^2, dual part of the fixed point error
    SCALAR_FIXED_POINT_PRIMAL_SQ,   // ||x - T(z)_x||^2, primal part
    SCALAR_FIXED_POINT_CROSS,       // (A^T dy)^T dx, cross term of the same error
    SCALAR_PRIMAL_RES_SQ,           // sum of squares of the primal residual
    SCALAR_PRIMAL_RES_MAX,          // infinity norm of the primal residual
    SCALAR_PRIMAL_SLACK_SUM,        // sum of the primal slacks, a dual objective term
    SCALAR_DUAL_RES_SQ,             // sum of squares of the dual residual
    SCALAR_DUAL_RES_MAX,            // infinity norm of the dual residual
    SCALAR_OBJECTIVE_DOT,           // c^T x, the primal objective
    SCALAR_DUAL_SLACK_DOT,          // (dual slack)^T x, the other dual objective term
    SCALAR_RESTART_PRIMAL_SQ,       // ||x - x_anchor||^2, the primal weight's PID input
    SCALAR_RESTART_DUAL_SQ,         // ||y - y_anchor||^2, the same on the dual side
    NUM_DEVICE_SCALARS
} device_scalar_t;

#define INFEAS_NUM_CANDIDATES 3 // candidate rays of one infeasibility check

// Scalars of one infeasibility candidate (cuPDLPx primal_ray_scalars_t and dual_ray_scalars_t):
// scalar q of candidate c is row INFEAS_SCALAR_ROW(c, q) of scalars_d.
typedef enum
{
    INFEAS_PRIMAL_MAX_ABS = 0,      // ||d||_inf in the original space; normalizes the reported statistics
    INFEAS_PRIMAL_OBJ,              // c^T d, the objective term
    INFEAS_PRIMAL_OBJ_ABS,          // |c|^T |d|, the same with absolute values
    INFEAS_PRIMAL_VIOL_MAX_SCALED,  // max violation of the sign conditions on A d, rescaled space
    INFEAS_PRIMAL_VIOL_MAX_ORIG,    // the violation in original units, reported only
    INFEAS_PRIMAL_PRODUCT_ABS_MAX,  // max_i (|A||d|)_i, scaled like the violation above (second round)
    INFEAS_DUAL_MAX_ABS,            // ||y||_inf in the original space
    INFEAS_DUAL_OBJ_CON_BOUNDS,     // l_c^T y^+ - u_c^T y^-, the constraint-bound part of the dual objective term
    INFEAS_DUAL_OBJ_CON_BOUNDS_ABS, // |l_c|^T y^+ + |u_c|^T y^-, the same with absolute values
    INFEAS_DUAL_OBJ_VAR_BOUNDS,     // l_v^T r^+ - u_v^T r^-, the variable-bound part
    INFEAS_DUAL_OBJ_VAR_BOUNDS_ABS, // |l_v|^T r^+ + |u_v|^T r^-, the same with absolute values
    INFEAS_DUAL_VIOL_MAX_SCALED,    // max violation of the sign conditions on r, rescaled space
    INFEAS_DUAL_VIOL_MAX_ORIG,      // the violation in original units, reported only
    INFEAS_DUAL_PRODUCT_ABS_MAX,    // max_j (|A^T||y|)_j, scaled like the violation above (second round)
    NUM_INFEAS_SCALARS
} infeas_scalar_t;

#define INFEAS_SCALAR_ROW(c, q) (NUM_DEVICE_SCALARS + NUM_INFEAS_SCALARS * (c) + (q))
#define NUM_ALL_SCALARS (NUM_DEVICE_SCALARS + INFEAS_NUM_CANDIDATES * NUM_INFEAS_SCALARS)

typedef struct batch_infeas_ctx batch_infeas_ctx_t;

// The objective and the bounds as the kernels read them: the scaled arrays times the
// bound-objective scale of the instance.
typedef struct
{
    const double *objective; // num_variables x objective_columns
    const double *lower;     // num_variables x bound_columns
    const double *upper;
    int objective_columns;
    int bound_columns;
    const double *objective_scale; // per instance
    const double *bound_scale;     // per instance
} batch_variable_data_t;

typedef struct
{
    const double *lower; // num_constraints x columns
    const double *upper;
    int columns;
    const double *bound_scale; // per instance
} batch_constraint_data_t;

struct batch_pdhg_solver_state
{
    int num_variables;
    int num_constraints;
    int batch_size;
    // the problem data, scaled by the diagonal scaling only (see batch_variable_data_t)
    double *variable_lower_bound; // num_variables x variable_bound_columns
    double *variable_upper_bound;
    double *objective_vector;       // num_variables x objective_columns
    double *constraint_lower_bound; // num_constraints x constraint_bound_columns
    double *constraint_upper_bound;
    int objective_columns;
    int variable_bound_columns;
    int constraint_bound_columns;
    cu_sparse_matrix_csr_t *constraint_matrix;
    cu_sparse_matrix_csr_t *constraint_matrix_t;
    int matrix_columns; // value_columns of the matrix and columns of its diagonal scaling
    int num_blocks_primal;
    int num_blocks_dual;
    int num_blocks_nnz;
    int num_blocks_primal_batch;
    int num_blocks_dual_batch;
    int num_blocks_batch;
    double *objective_vector_norm; // host, per instance
    double *constraint_bound_norm; // host, per instance

    double *initial_primal_solution;
    double *current_primal_solution;
    double *pdhg_primal_solution;
    double *reflected_primal_solution;
    double *dual_product;
    double *initial_dual_solution;
    double *current_dual_solution;
    double *pdhg_dual_solution;
    double *reflected_dual_solution;
    double *primal_product;
    double *dual_slack;
    double *step_size;          // host, per instance
    double *max_singular_value; // host, per instance
    double *primal_weight;      // host, per instance
    double *d_primal_step_size;
    double *d_dual_step_size;
    int *d_inner_count;
    int total_count;

    double *constraint_rescaling;       // num_constraints x matrix_columns, the cumulative row scaling
    double *variable_rescaling;         // num_variables x matrix_columns, the cumulative column scaling
    double *constraint_bound_rescaling; // host, per instance
    double *objective_vector_rescaling; // host, per instance
    double *d_constraint_bound_rescaling;
    double *d_objective_vector_rescaling;
    double rescaling_time_sec;

    double reflection_coefficient;
    batch_norm_type_t optimality_norm;
    batch_spmm_backend_t spmm_backend;
    int cusparse_spmm_algorithm;
    bool use_cuda_graph;
    int device;

    cusparseHandle_t sparse_handle;
    cublasHandle_t blas_handle;
    void *spmm_ctx;

    unsigned char *d_restart_mask;
    double *reduce_partial;
    double *reduce_result;
    double *reduce_result_h; // pinned
    double *layout_buffer;   // max(num_variables, num_constraints) * batch_size

    // termination check
    double *scalars_d; // NUM_ALL_SCALARS x batch_size
    double *scalars_h; // pinned, so that the copy is asynchronous
    double *delta_dual_solution;
    double *delta_dual_product;     // A^T delta_dual_solution, scratch of the fixed point error
    bool detect_infeasibility;      // BATCH_INFEASIBILITY_DETECTION_ON: every check forms the candidates
    batch_infeas_ctx_t *infeas_ctx; // created at the first use

    // host, per instance: results of the last check and state of the restart scheme
    double *absolute_primal_residual;
    double *relative_primal_residual;
    double *absolute_dual_residual;
    double *relative_dual_residual;
    double *primal_objective_value;
    double *dual_objective_value;
    double *objective_gap;
    double *relative_objective_gap;
    double *fixed_point_error;
    double *initial_fixed_point_error;
    double *last_trial_fixed_point_error;
    double *primal_weight_error_sum;
    double *primal_weight_last_error;
    double *best_primal_weight;
    double *initial_primal_weight; // the primal weights of the setup, for batch_reset_primal_weight
    double *best_primal_dual_residual_gap;
    double *max_primal_ray_infeasibility;
    double *primal_ray_linear_objective;
    double *primal_ray_certificate_error;
    double *max_dual_ray_infeasibility;
    double *dual_ray_objective;
    double *dual_ray_certificate_error;
    int *inner_count;
    int *restart_count;
    int *iteration_count; // total_count when the instance terminated
    batch_termination_reason_t *termination_reason;
    unsigned char *restart_mask;
    unsigned char *active; // 1 while the instance iterates
    unsigned char *d_active;
    int total_restart_count;
    int logged_restart_count; // total_restart_count at the last printed row
    double *base_step_size;   // the step sizes of the setup
    double start_time;
    double cumulative_time_sec;

    bool restart_pending; // the next window records the fixed point error of the restarted instances
    bool solve_checked;   // the starting point of the solve has been checked

    cudaGraphExec_t graph_exec; // window of batch_run_pdhg_iterations
    int graph_num_iterations;
    cudaGraphExec_t check_graph_exec; // window of batch_iterate with the termination check
    int check_graph_frequency;
    bool check_graph_detect; // whether the captured check forms the infeasibility candidates
    cudaStream_t stream;
};

typedef struct
{
    double *con_rescale;       // num_constraints x matrix_columns
    double *var_rescale;       // num_variables x matrix_columns
    double *con_bound_rescale; // host, per instance
    double *obj_vec_rescale;   // host, per instance
    double rescaling_time_sec;
} rescale_info_t;
