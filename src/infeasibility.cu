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

// Detection of primal and dual infeasibility from ray certificates, modified from cuPDLPx
// src/infeasibility.cu.

#include "infeasibility.h"
#include "reduce.h"
#include "termination.h"
#include "utils.h"

#include <math.h>

// Statistics of one candidate ray in original units, and whether each side
// passed its objective margin. Lives for one batch_compute_infeasibility_host call.
typedef struct
{
    double max_primal_ray_infeasibility;
    double primal_ray_linear_objective;
    double max_dual_ray_infeasibility;
    double dual_ray_objective;
    // the objective terms with absolute values; the margin is measured against them
    double primal_objective_abs;
    double dual_objective_abs;
    bool primal_passes_margin;
    bool dual_passes_margin;
} ray_candidate_stats_t;

// out[i] = |x[i]|; out may be x.
__global__ void abs_kernel(double *out, const double *x, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        out[i] = fabs(x[i]);
}

// The candidates are the columns of dense n x 3K and m x 3K matrices, candidate c of instance b in
// column c * K + b, so one SpMM applies A or A^T to all of them. |A| and |A^T| reuse the CSR
// indices of A and A^T.
struct batch_infeas_ctx
{
    double *abs_val_A; // cuSPARSE only, else NULL
    double *abs_val_AT;
    cu_sparse_matrix_csr_t abs_A;     // the indices of A with the values |A|
    cu_sparse_matrix_csr_t abs_AT;    // the indices of A^T with the values |A^T|
    void *spmm_ctx;                   // A and A^T on the INFEAS_NUM_CANDIDATES * K columns
    void *abs_spmm_ctx;               // |A| and |A^T| on the same columns
    double *inv_variable_rescaling;   // 1 / variable_rescaling, so the reductions multiply
    double *inv_constraint_rescaling; // 1 / constraint_rescaling
    // first round, then second round
    double *D;                    // n x 3K: primal candidates, then |D|
    double *Y;                    // m x 3K: dual candidates, then |Y|
    double *prod_m;               // m x 3K: A D, then |A||D|
    double *prod_n;               // n x 3K: A^T Y, then |A^T||Y|
    ray_candidate_stats_t *stats; // host, INFEAS_NUM_CANDIDATES per instance
};

__device__ __forceinline__ size_t candidate_entry(int row, int c, int b, int batch_size)
{
    return ((size_t)row * INFEAS_NUM_CANDIDATES + c) * batch_size + b;
}

// Sign conditions of a primal ray: (A d)_i >= 0 under a finite lower bound and
// <= 0 under a finite upper bound.
__host__ __device__ __forceinline__ double primal_ray_row_violation(double ad, bool lb_finite, bool ub_finite)
{
    return (lb_finite ? fmax(-ad, 0.0) : 0.0) + (ub_finite ? fmax(ad, 0.0) : 0.0);
}

// Sign conditions of a dual ray on r = -A^T y: r_j > 0 needs a finite lower bound
// on x_j and r_j < 0 a finite upper bound.
__host__ __device__ __forceinline__ double dual_ray_reduced_cost_violation(double r, bool lb_finite, bool ub_finite)
{
    return (lb_finite ? 0.0 : fmax(r, 0.0)) + (ub_finite ? 0.0 : fmax(-r, 0.0));
}

// Dual objective term of an entry v (y_i or r_j): v^+ times the finite lower bound plus v^- times
// the finite upper bound (cuPDLPx bound_term); at most one of the products is nonzero.
__device__ __forceinline__ double bound_product(double v, double lower_finite, double upper_finite)
{
    return v * (v > 0.0 ? lower_finite : upper_finite);
}

__global__ void reciprocal_kernel(double *__restrict__ out, const double *__restrict__ x, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        out[i] = 1.0 / x[i];
}

// The three candidates of an iterate z: T(z) - z = reflected - T(z), T(z), and T(z) - z^0.
__device__ __forceinline__ void
candidate_directions(double pdhg, double reflected, double initial, double v[INFEAS_NUM_CANDIDATES])
{
    v[0] = reflected - pdhg;
    v[1] = pdhg;
    v[2] = pdhg - initial;
}

// Forms the candidates of one entry and projects them onto the sign conditions.
__global__ void form_primal_candidates_kernel(const double *__restrict__ pdhg,
                                              const double *__restrict__ reflected,
                                              const double *__restrict__ initial,
                                              batch_variable_data_t vars,
                                              double *__restrict__ D,
                                              int n,
                                              int batch_size)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    int row = i / batch_size;
    int b = i - row * batch_size;
    double v[INFEAS_NUM_CANDIDATES];
    candidate_directions(pdhg[i], reflected[i], initial[i], v);
    double lb, ub;
    variable_bounds_at(&vars, row, b, &lb, &ub);
    bool lb_finite = isfinite(lb), ub_finite = isfinite(ub);
#pragma unroll
    for (int c = 0; c < INFEAS_NUM_CANDIDATES; c++)
    {
        double w = v[c];
        if (lb_finite)
            w = fmax(w, 0.0);
        if (ub_finite)
            w = fmin(w, 0.0);
        D[candidate_entry(row, c, b, batch_size)] = w;
    }
}

__global__ void form_dual_candidates_kernel(const double *__restrict__ pdhg,
                                            const double *__restrict__ reflected,
                                            const double *__restrict__ initial,
                                            batch_constraint_data_t cons,
                                            double *__restrict__ Y,
                                            int m,
                                            int batch_size)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= m)
        return;
    int row = i / batch_size;
    int b = i - row * batch_size;
    double v[INFEAS_NUM_CANDIDATES];
    candidate_directions(pdhg[i], reflected[i], initial[i], v);
    double lb, ub;
    constraint_data_at(&cons, row, b, &lb, &ub);
    bool lb_infinite = !isfinite(lb), ub_infinite = !isfinite(ub);
#pragma unroll
    for (int c = 0; c < INFEAS_NUM_CANDIDATES; c++)
    {
        double w = v[c];
        if (lb_infinite)
            w = fmin(w, 0.0);
        if (ub_infinite)
            w = fmax(w, 0.0);
        Y[candidate_entry(row, c, b, batch_size)] = w;
    }
}

// primal ray d of candidate c: rows INFEAS_PRIMAL_MAX_ABS, INFEAS_PRIMAL_OBJ, INFEAS_PRIMAL_OBJ_ABS
__global__ void primal_ray_variable_kernel(const double *__restrict__ D,
                                           batch_variable_data_t vars,
                                           const double *__restrict__ inv_variable_rescaling,
                                           int rescaling_columns,
                                           int c,
                                           int num_variables,
                                           int batch_size,
                                           double *__restrict__ partial)
{
    __shared__ double shared[REDUCE_BLOCK_Y][REDUCE_BLOCK_X];
    int b = blockIdx.x * REDUCE_BLOCK_X + threadIdx.x;
    double max_abs = 0.0, obj = 0.0, obj_abs = 0.0;
    if (b < batch_size)
    {
        for (int row = blockIdx.y * REDUCE_BLOCK_Y + threadIdx.y; row < num_variables;
             row += gridDim.y * REDUCE_BLOCK_Y)
        {
            double d = D[candidate_entry(row, c, b, batch_size)];
            double term = objective_at(&vars, row, b) * d;
            max_abs = fmax(max_abs, fabs(d) * batch_value_at(inv_variable_rescaling, rescaling_columns, row, b));
            obj += term;
            obj_abs += fabs(term);
        }
    }
    max_abs = block_reduce_rows_max(max_abs, shared);
    obj = block_reduce_rows_sum(obj, shared);
    obj_abs = block_reduce_rows_sum(obj_abs, shared);
    if (threadIdx.y == 0 && b < batch_size)
    {
        double *out = partial + blockIdx.y * 3 * batch_size + b;
        out[0 * batch_size] = max_abs;
        out[1 * batch_size] = obj;
        out[2 * batch_size] = obj_abs;
    }
}

// sign conditions on A d of candidate c: rows INFEAS_PRIMAL_VIOL_MAX_SCALED and _ORIG
__global__ void primal_ray_constraint_kernel(const double *__restrict__ prod_m,
                                             batch_constraint_data_t cons,
                                             const double *__restrict__ constraint_rescaling,
                                             int rescaling_columns,
                                             int c,
                                             int num_constraints,
                                             int batch_size,
                                             double *__restrict__ partial)
{
    __shared__ double shared[REDUCE_BLOCK_Y][REDUCE_BLOCK_X];
    int b = blockIdx.x * REDUCE_BLOCK_X + threadIdx.x;
    double viol_scaled = 0.0, viol_orig = 0.0;
    if (b < batch_size)
    {
        for (int row = blockIdx.y * REDUCE_BLOCK_Y + threadIdx.y; row < num_constraints;
             row += gridDim.y * REDUCE_BLOCK_Y)
        {
            double lower, upper;
            constraint_data_at(&cons, row, b, &lower, &upper);
            double viol = primal_ray_row_violation(
                prod_m[candidate_entry(row, c, b, batch_size)], isfinite(lower), isfinite(upper));
            viol_scaled = fmax(viol_scaled, viol);
            viol_orig = fmax(viol_orig, viol * batch_value_at(constraint_rescaling, rescaling_columns, row, b));
        }
    }
    viol_scaled = block_reduce_rows_max(viol_scaled, shared);
    viol_orig = block_reduce_rows_max(viol_orig, shared);
    if (threadIdx.y == 0 && b < batch_size)
    {
        double *out = partial + blockIdx.y * 2 * batch_size + b;
        out[0 * batch_size] = viol_scaled;
        out[1 * batch_size] = viol_orig;
    }
}

// dual ray y of candidate c: rows INFEAS_DUAL_MAX_ABS, INFEAS_DUAL_OBJ_CON_BOUNDS and _ABS
__global__ void dual_ray_constraint_kernel(const double *__restrict__ Y,
                                           batch_constraint_data_t cons,
                                           const double *__restrict__ inv_constraint_rescaling,
                                           int rescaling_columns,
                                           int c,
                                           int num_constraints,
                                           int batch_size,
                                           double *__restrict__ partial)
{
    __shared__ double shared[REDUCE_BLOCK_Y][REDUCE_BLOCK_X];
    int b = blockIdx.x * REDUCE_BLOCK_X + threadIdx.x;
    double max_abs = 0.0, obj = 0.0, obj_abs = 0.0;
    if (b < batch_size)
    {
        for (int row = blockIdx.y * REDUCE_BLOCK_Y + threadIdx.y; row < num_constraints;
             row += gridDim.y * REDUCE_BLOCK_Y)
        {
            double lower, upper;
            constraint_data_at(&cons, row, b, &lower, &upper);
            double y = Y[candidate_entry(row, c, b, batch_size)];
            double term = bound_product(y, finite_or_zero(lower), finite_or_zero(upper));
            max_abs = fmax(max_abs, fabs(y) * batch_value_at(inv_constraint_rescaling, rescaling_columns, row, b));
            obj += term;
            obj_abs += fabs(term);
        }
    }
    max_abs = block_reduce_rows_max(max_abs, shared);
    obj = block_reduce_rows_sum(obj, shared);
    obj_abs = block_reduce_rows_sum(obj_abs, shared);
    if (threadIdx.y == 0 && b < batch_size)
    {
        double *out = partial + blockIdx.y * 3 * batch_size + b;
        out[0 * batch_size] = max_abs;
        out[1 * batch_size] = obj;
        out[2 * batch_size] = obj_abs;
    }
}

// reduced cost r = -A^T y of candidate c: rows INFEAS_DUAL_OBJ_VAR_BOUNDS, _ABS and
// INFEAS_DUAL_VIOL_MAX_SCALED, _ORIG
__global__ void dual_ray_variable_kernel(const double *__restrict__ prod_n,
                                         batch_variable_data_t vars,
                                         const double *__restrict__ variable_rescaling,
                                         int rescaling_columns,
                                         int c,
                                         int num_variables,
                                         int batch_size,
                                         double *__restrict__ partial)
{
    __shared__ double shared[REDUCE_BLOCK_Y][REDUCE_BLOCK_X];
    int b = blockIdx.x * REDUCE_BLOCK_X + threadIdx.x;
    double obj = 0.0, obj_abs = 0.0, viol_scaled = 0.0, viol_orig = 0.0;
    if (b < batch_size)
    {
        for (int row = blockIdx.y * REDUCE_BLOCK_Y + threadIdx.y; row < num_variables;
             row += gridDim.y * REDUCE_BLOCK_Y)
        {
            double r = -prod_n[candidate_entry(row, c, b, batch_size)];
            double lower, upper;
            variable_bounds_at(&vars, row, b, &lower, &upper);
            double term = bound_product(r, finite_or_zero(lower), finite_or_zero(upper));
            obj += term;
            obj_abs += fabs(term);
            double viol = dual_ray_reduced_cost_violation(r, isfinite(lower), isfinite(upper));
            viol_scaled = fmax(viol_scaled, viol);
            viol_orig = fmax(viol_orig, viol * batch_value_at(variable_rescaling, rescaling_columns, row, b));
        }
    }
    obj = block_reduce_rows_sum(obj, shared);
    obj_abs = block_reduce_rows_sum(obj_abs, shared);
    viol_scaled = block_reduce_rows_max(viol_scaled, shared);
    viol_orig = block_reduce_rows_max(viol_orig, shared);
    if (threadIdx.y == 0 && b < batch_size)
    {
        double *out = partial + blockIdx.y * 4 * batch_size + b;
        out[0 * batch_size] = obj;
        out[1 * batch_size] = obj_abs;
        out[2 * batch_size] = viol_scaled;
        out[3 * batch_size] = viol_orig;
    }
}

// max over the rows of candidate c of a product (second round)
__global__ void candidate_max_kernel(
    const double *__restrict__ values, int c, int num_rows, int batch_size, double *__restrict__ partial)
{
    __shared__ double shared[REDUCE_BLOCK_Y][REDUCE_BLOCK_X];
    int b = blockIdx.x * REDUCE_BLOCK_X + threadIdx.x;
    double max_value = 0.0;
    if (b < batch_size)
    {
        for (int row = blockIdx.y * REDUCE_BLOCK_Y + threadIdx.y; row < num_rows; row += gridDim.y * REDUCE_BLOCK_Y)
        {
            max_value = fmax(max_value, values[candidate_entry(row, c, b, batch_size)]);
        }
    }
    max_value = block_reduce_rows_max(max_value, shared);
    if (threadIdx.y == 0 && b < batch_size)
    {
        partial[blockIdx.y * batch_size + b] = max_value;
    }
}

static double *infeas_row(const batch_pdhg_solver_state_t *state, double *scalars, int c, int q)
{
    return scalars + (size_t)INFEAS_SCALAR_ROW(c, q) * state->batch_size;
}

static double host_scalar(const batch_pdhg_solver_state_t *state, int c, int q, int b)
{
    return state->scalars_h[(size_t)INFEAS_SCALAR_ROW(c, q) * state->batch_size + b];
}

// First-round scalars of candidate c. Violations are reduced in the rescaled
// space, which decides the certificate, and in original units, which are reported.
static void launch_candidate_reductions(batch_pdhg_solver_state_t *state, int c)
{
    batch_infeas_ctx_t *ctx = state->infeas_ctx;
    const int n = state->num_variables, m = state->num_constraints, batch_size = state->batch_size;
    const int groups_n = batch_reduce_groups(n), groups_m = batch_reduce_groups(m);
    dim3 block(REDUCE_BLOCK_X, REDUCE_BLOCK_Y);
    dim3 grid_n((batch_size + REDUCE_BLOCK_X - 1) / REDUCE_BLOCK_X, groups_n);
    dim3 grid_m((batch_size + REDUCE_BLOCK_X - 1) / REDUCE_BLOCK_X, groups_m);

    // primal ray d
    primal_ray_variable_kernel<<<grid_n, block, 0, state->stream>>>(ctx->D,
                                                                    batch_variable_data(state),
                                                                    ctx->inv_variable_rescaling,
                                                                    state->matrix_columns,
                                                                    c,
                                                                    n,
                                                                    batch_size,
                                                                    state->reduce_partial);
    batch_sum_partials(state, groups_n, 3, 1u << 0, infeas_row(state, state->scalars_d, c, INFEAS_PRIMAL_MAX_ABS));
    primal_ray_constraint_kernel<<<grid_m, block, 0, state->stream>>>(ctx->prod_m,
                                                                      batch_constraint_data(state),
                                                                      state->constraint_rescaling,
                                                                      state->matrix_columns,
                                                                      c,
                                                                      m,
                                                                      batch_size,
                                                                      state->reduce_partial);
    batch_sum_partials(state,
                       groups_m,
                       2,
                       (1u << 0) | (1u << 1),
                       infeas_row(state, state->scalars_d, c, INFEAS_PRIMAL_VIOL_MAX_SCALED));

    // dual ray y and its reduced cost r = -A^T y
    dual_ray_constraint_kernel<<<grid_m, block, 0, state->stream>>>(ctx->Y,
                                                                    batch_constraint_data(state),
                                                                    ctx->inv_constraint_rescaling,
                                                                    state->matrix_columns,
                                                                    c,
                                                                    m,
                                                                    batch_size,
                                                                    state->reduce_partial);
    batch_sum_partials(state, groups_m, 3, 1u << 0, infeas_row(state, state->scalars_d, c, INFEAS_DUAL_MAX_ABS));
    dual_ray_variable_kernel<<<grid_n, block, 0, state->stream>>>(ctx->prod_n,
                                                                  batch_variable_data(state),
                                                                  state->variable_rescaling,
                                                                  state->matrix_columns,
                                                                  c,
                                                                  n,
                                                                  batch_size,
                                                                  state->reduce_partial);
    batch_sum_partials(
        state, groups_n, 4, (1u << 2) | (1u << 3), infeas_row(state, state->scalars_d, c, INFEAS_DUAL_OBJ_VAR_BOUNDS));
}

batch_infeas_ctx_t *batch_infeasibility_context_create(batch_pdhg_solver_state_t *state)
{
    batch_infeas_ctx_t *ctx = (batch_infeas_ctx_t *)safe_calloc(1, sizeof(batch_infeas_ctx_t));
    const int n = state->num_variables, m = state->num_constraints;
    const int columns = INFEAS_NUM_CANDIDATES * state->batch_size;
    const cu_sparse_matrix_csr_t *A = state->constraint_matrix, *AT = state->constraint_matrix_t;
    const int nnz = A->num_nonzeros;

    // |A| and |A^T|: the kernel takes absolute values on the fly, cuSPARSE needs copies
    const bool absolute_copies = state->spmm_backend == BATCH_SPMM_CUSPARSE && state->matrix_columns == 1;
    ctx->abs_A = *A;
    ctx->abs_AT = *AT;
    if (absolute_copies)
    {
        CUDA_CHECK(cudaMalloc(&ctx->abs_val_A, (size_t)nnz * sizeof(double)));
        CUDA_CHECK(cudaMalloc(&ctx->abs_val_AT, (size_t)nnz * sizeof(double)));
        abs_kernel<<<state->num_blocks_nnz, THREADS_PER_BLOCK, 0, state->stream>>>(ctx->abs_val_A, A->val, nnz);
        abs_kernel<<<state->num_blocks_nnz, THREADS_PER_BLOCK, 0, state->stream>>>(ctx->abs_val_AT, AT->val, nnz);
        CUDA_CHECK(cudaGetLastError());
        ctx->abs_A.val = ctx->abs_val_A;
        ctx->abs_AT.val = ctx->abs_val_AT;
    }

    const int variable_entries = n * state->matrix_columns, constraint_entries = m * state->matrix_columns;
    CUDA_CHECK(cudaMalloc(&ctx->inv_variable_rescaling, (size_t)variable_entries * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&ctx->inv_constraint_rescaling, (size_t)constraint_entries * sizeof(double)));
    reciprocal_kernel<<<batch_num_blocks(variable_entries), THREADS_PER_BLOCK, 0, state->stream>>>(
        ctx->inv_variable_rescaling, state->variable_rescaling, variable_entries);
    reciprocal_kernel<<<batch_num_blocks(constraint_entries), THREADS_PER_BLOCK, 0, state->stream>>>(
        ctx->inv_constraint_rescaling, state->constraint_rescaling, constraint_entries);
    CUDA_CHECK(cudaGetLastError());

    CUDA_CHECK(cudaMalloc(&ctx->D, (size_t)n * columns * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&ctx->prod_n, (size_t)n * columns * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&ctx->Y, (size_t)m * columns * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&ctx->prod_m, (size_t)m * columns * sizeof(double)));

    // the products use the backend of the iterations
    ctx->spmm_ctx = batch_spmm_ctx_create(state->sparse_handle,
                                          state->stream,
                                          A,
                                          AT,
                                          columns,
                                          state->spmm_backend,
                                          state->cusparse_spmm_algorithm,
                                          false,
                                          ctx->D,
                                          ctx->prod_m,
                                          ctx->Y,
                                          ctx->prod_n);
    ctx->abs_spmm_ctx = batch_spmm_ctx_create(state->sparse_handle,
                                              state->stream,
                                              &ctx->abs_A,
                                              &ctx->abs_AT,
                                              columns,
                                              state->spmm_backend,
                                              state->cusparse_spmm_algorithm,
                                              !absolute_copies,
                                              ctx->D,
                                              ctx->prod_m,
                                              ctx->Y,
                                              ctx->prod_n);
    ctx->stats = (ray_candidate_stats_t *)safe_malloc((size_t)columns * sizeof(ray_candidate_stats_t));
    return ctx;
}

void batch_infeasibility_context_destroy(batch_infeas_ctx_t *ctx)
{
    if (!ctx)
        return;
    batch_spmm_ctx_destroy(ctx->spmm_ctx);
    batch_spmm_ctx_destroy(ctx->abs_spmm_ctx);
    void *bufs[] = {ctx->abs_val_A,
                    ctx->abs_val_AT,
                    ctx->inv_variable_rescaling,
                    ctx->inv_constraint_rescaling,
                    ctx->D,
                    ctx->Y,
                    ctx->prod_m,
                    ctx->prod_n};
    for (size_t i = 0; i < sizeof(bufs) / sizeof(bufs[0]); i++)
        if (bufs[i])
            CUDA_CHECK(cudaFree(bufs[i]));
    free(ctx->stats);
    free(ctx);
}

// On an infeasible problem the PDHG iterates diverge along a direction whose
// primal or dual part is an infeasibility certificate. Three candidates are
// tried: T(z) - z, T(z), and T(z) - z^0 (the displacement since the last
// restart). After projection onto the sign conditions, a primal ray d
// certifies dual infeasibility and a dual ray y primal infeasibility when
//   -c^T d   >= delta |c|^T |d|           and  viol(A d)   / max_i (|A||d|)_i   <= eps
//   Omega(y) >= delta sum |Omega terms|   and  viol(A^T y) / max_j (|A^T||y|)_j <= eps
// with delta = infeasible_ray_objective_margin and eps = eps_infeasible_relative.
// The ratio is taken in the rescaled space, where rows have comparable scales;
// in original units a large row can hide a violated one.
void batch_compute_infeasibility_device(batch_pdhg_solver_state_t *state)
{
    batch_infeas_ctx_t *ctx = state->infeas_ctx;
    const int batch_size = state->batch_size;

    form_primal_candidates_kernel<<<state->num_blocks_primal_batch, THREADS_PER_BLOCK, 0, state->stream>>>(
        state->pdhg_primal_solution,
        state->reflected_primal_solution,
        state->initial_primal_solution,
        batch_variable_data(state),
        ctx->D,
        state->num_variables * batch_size,
        batch_size);
    form_dual_candidates_kernel<<<state->num_blocks_dual_batch, THREADS_PER_BLOCK, 0, state->stream>>>(
        state->pdhg_dual_solution,
        state->reflected_dual_solution,
        state->initial_dual_solution,
        batch_constraint_data(state),
        ctx->Y,
        state->num_constraints * batch_size,
        batch_size);

    batch_spmm_Ax(state->sparse_handle, ctx->spmm_ctx, ctx->D, ctx->prod_m);
    batch_spmm_ATx(state->sparse_handle, ctx->spmm_ctx, ctx->Y, ctx->prod_n);

    // everything that needs D, Y or the products, before the second round overwrites them
    for (int c = 0; c < INFEAS_NUM_CANDIDATES; c++)
    {
        launch_candidate_reductions(state, c);
    }
}

// a / b, or 0 when b is 0: a ray of zero norm has no statistics.
static double divide_or_zero(double a, double b)
{
    return b > 0.0 ? a / b : 0.0;
}

// violation / product_abs_max. A zero product certifies only a zero violation.
static double certificate_error(double violation, double product_abs_max)
{
    if (product_abs_max > 0.0)
        return violation / product_abs_max;
    return violation > 0.0 ? INFINITY : 0.0;
}

// Ray statistics in original units and the objective margin test of every candidate.
static void evaluate_objective_margins(const batch_pdhg_solver_state_t *state,
                                       int b,
                                       double objective_margin,
                                       ray_candidate_stats_t *stats)
{
    const double bound_rescaling = state->constraint_bound_rescaling[b];
    const double objective_rescaling = state->objective_vector_rescaling[b];
    const double objective_scale = bound_rescaling * objective_rescaling;

    for (int c = 0; c < INFEAS_NUM_CANDIDATES; c++)
    {
        const double primal_max_abs = host_scalar(state, c, INFEAS_PRIMAL_MAX_ABS, b) / bound_rescaling;
        const double dual_max_abs = host_scalar(state, c, INFEAS_DUAL_MAX_ABS, b) / objective_rescaling;
        const double dual_obj =
            host_scalar(state, c, INFEAS_DUAL_OBJ_CON_BOUNDS, b) + host_scalar(state, c, INFEAS_DUAL_OBJ_VAR_BOUNDS, b);
        const double dual_obj_abs = host_scalar(state, c, INFEAS_DUAL_OBJ_CON_BOUNDS_ABS, b) +
            host_scalar(state, c, INFEAS_DUAL_OBJ_VAR_BOUNDS_ABS, b);
        ray_candidate_stats_t *out = &stats[c];

        out->primal_ray_linear_objective =
            divide_or_zero(host_scalar(state, c, INFEAS_PRIMAL_OBJ, b) / objective_scale, primal_max_abs);
        out->primal_objective_abs =
            divide_or_zero(host_scalar(state, c, INFEAS_PRIMAL_OBJ_ABS, b) / objective_scale, primal_max_abs);
        out->max_primal_ray_infeasibility =
            divide_or_zero(host_scalar(state, c, INFEAS_PRIMAL_VIOL_MAX_ORIG, b) / bound_rescaling, primal_max_abs);
        out->dual_ray_objective = divide_or_zero(dual_obj / objective_scale, dual_max_abs);
        out->dual_objective_abs = divide_or_zero(dual_obj_abs / objective_scale, dual_max_abs);
        out->max_dual_ray_infeasibility =
            divide_or_zero(host_scalar(state, c, INFEAS_DUAL_VIOL_MAX_ORIG, b) / objective_rescaling, dual_max_abs);

        out->primal_passes_margin = out->primal_ray_linear_objective < 0.0 && out->primal_objective_abs > 0.0 &&
            -out->primal_ray_linear_objective >= objective_margin * out->primal_objective_abs;
        out->dual_passes_margin = out->dual_ray_objective > 0.0 && out->dual_objective_abs > 0.0 &&
            out->dual_ray_objective >= objective_margin * out->dual_objective_abs;
    }
}

static void launch_primal_abs_reductions(batch_pdhg_solver_state_t *state)
{
    const int m = state->num_constraints, batch_size = state->batch_size;
    const int groups = batch_reduce_groups(m);
    dim3 block(REDUCE_BLOCK_X, REDUCE_BLOCK_Y);
    dim3 grid((batch_size + REDUCE_BLOCK_X - 1) / REDUCE_BLOCK_X, groups);
    for (int c = 0; c < INFEAS_NUM_CANDIDATES; c++)
    {
        candidate_max_kernel<<<grid, block, 0, state->stream>>>(
            state->infeas_ctx->prod_m, c, m, batch_size, state->reduce_partial);
        batch_sum_partials(state, groups, 1, 1u, infeas_row(state, state->scalars_d, c, INFEAS_PRIMAL_PRODUCT_ABS_MAX));
    }
}

static void launch_dual_abs_reductions(batch_pdhg_solver_state_t *state)
{
    const int n = state->num_variables, batch_size = state->batch_size;
    const int groups = batch_reduce_groups(n);
    dim3 block(REDUCE_BLOCK_X, REDUCE_BLOCK_Y);
    dim3 grid((batch_size + REDUCE_BLOCK_X - 1) / REDUCE_BLOCK_X, groups);
    for (int c = 0; c < INFEAS_NUM_CANDIDATES; c++)
    {
        candidate_max_kernel<<<grid, block, 0, state->stream>>>(
            state->infeas_ctx->prod_n, c, n, batch_size, state->reduce_partial);
        batch_sum_partials(state, groups, 1, 1u, infeas_row(state, state->scalars_d, c, INFEAS_DUAL_PRODUCT_ABS_MAX));
    }
}

// Second round for the sides that need it: D becomes |D| in place and prod_m
// becomes |A||D|; likewise on the dual side.
static void launch_abs_products(batch_pdhg_solver_state_t *state, bool primal_side, bool dual_side)
{
    batch_infeas_ctx_t *ctx = state->infeas_ctx;
    const int columns = INFEAS_NUM_CANDIDATES * state->batch_size;

    if (primal_side)
    {
        const int total = state->num_variables * columns;
        abs_kernel<<<batch_num_blocks(total), THREADS_PER_BLOCK, 0, state->stream>>>(ctx->D, ctx->D, total);
        batch_spmm_Ax(state->sparse_handle, ctx->abs_spmm_ctx, ctx->D, ctx->prod_m);
        launch_primal_abs_reductions(state);
    }
    if (dual_side)
    {
        const int total = state->num_constraints * columns;
        abs_kernel<<<batch_num_blocks(total), THREADS_PER_BLOCK, 0, state->stream>>>(ctx->Y, ctx->Y, total);
        batch_spmm_ATx(state->sparse_handle, ctx->abs_spmm_ctx, ctx->Y, ctx->prod_n);
        launch_dual_abs_reductions(state);
    }
    CUDA_CHECK(cudaGetLastError());
}

// Keeps the candidate with the smallest certificate error per side. A side with
// no candidate past the margin reports candidate 0 with an infinite error.
static void select_best_candidates(batch_pdhg_solver_state_t *state, int b, const ray_candidate_stats_t *stats)
{
    int best_primal = 0, best_dual = 0;
    double best_primal_error = INFINITY, best_dual_error = INFINITY;
    for (int c = 0; c < INFEAS_NUM_CANDIDATES; c++)
    {
        double primal_error = stats[c].primal_passes_margin
            ? certificate_error(host_scalar(state, c, INFEAS_PRIMAL_VIOL_MAX_SCALED, b),
                                host_scalar(state, c, INFEAS_PRIMAL_PRODUCT_ABS_MAX, b))
            : INFINITY;
        double dual_error = stats[c].dual_passes_margin
            ? certificate_error(host_scalar(state, c, INFEAS_DUAL_VIOL_MAX_SCALED, b),
                                host_scalar(state, c, INFEAS_DUAL_PRODUCT_ABS_MAX, b))
            : INFINITY;
        if (primal_error < best_primal_error)
        {
            best_primal_error = primal_error;
            best_primal = c;
        }
        if (dual_error < best_dual_error)
        {
            best_dual_error = dual_error;
            best_dual = c;
        }
    }
    state->max_primal_ray_infeasibility[b] = stats[best_primal].max_primal_ray_infeasibility;
    state->primal_ray_linear_objective[b] = stats[best_primal].primal_ray_linear_objective;
    state->primal_ray_certificate_error[b] = best_primal_error;
    state->max_dual_ray_infeasibility[b] = stats[best_dual].max_dual_ray_infeasibility;
    state->dual_ray_objective[b] = stats[best_dual].dual_ray_objective;
    state->dual_ray_certificate_error[b] = best_dual_error;
}

// Copies the candidate scalars of all instances to the host and waits.
static void fetch_infeasibility_scalars(batch_pdhg_solver_state_t *state)
{
    const size_t offset = (size_t)NUM_DEVICE_SCALARS * state->batch_size;
    const size_t count = (size_t)(NUM_ALL_SCALARS - NUM_DEVICE_SCALARS) * state->batch_size;
    CUDA_CHECK(cudaMemcpyAsync(state->scalars_h + offset,
                               state->scalars_d + offset,
                               count * sizeof(double),
                               cudaMemcpyDeviceToHost,
                               state->stream));
    CUDA_CHECK(cudaStreamSynchronize(state->stream));
}

// Runs the second round here, with one more synchronization, only when some candidate passes its
// objective margin.
void batch_compute_infeasibility_host(batch_pdhg_solver_state_t *state, double objective_margin)
{
    ray_candidate_stats_t *stats = state->infeas_ctx->stats;
    bool primal_side = false, dual_side = false;
    for (int b = 0; b < state->batch_size; ++b)
    {
        if (!state->active[b])
        {
            continue;
        }
        ray_candidate_stats_t *instance_stats = stats + (size_t)b * INFEAS_NUM_CANDIDATES;
        evaluate_objective_margins(state, b, objective_margin, instance_stats);
        for (int c = 0; c < INFEAS_NUM_CANDIDATES; c++)
        {
            primal_side = primal_side || instance_stats[c].primal_passes_margin;
            dual_side = dual_side || instance_stats[c].dual_passes_margin;
        }
    }
    if (primal_side || dual_side)
    {
        launch_abs_products(state, primal_side, dual_side);
        fetch_infeasibility_scalars(state);
    }
    for (int b = 0; b < state->batch_size; ++b)
    {
        if (state->active[b])
        {
            select_best_candidates(state, b, stats + (size_t)b * INFEAS_NUM_CANDIDATES);
        }
    }
}

void batch_compute_infeasibility(batch_pdhg_solver_state_t *state, double objective_margin)
{
    batch_compute_infeasibility_device(state);
    fetch_infeasibility_scalars(state);
    batch_compute_infeasibility_host(state, objective_margin);
}
