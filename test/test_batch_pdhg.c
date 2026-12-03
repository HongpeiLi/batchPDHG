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

// Correctness tests of batchPDHG. Usage: test_batch_pdhg [device]

#include "batch_pdhg.h"
#include "cpu_reference.h"
#include "lp_generator.h"
#include "test_common.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// A schedule: iterations[s] iterations, then, if restart[s], a restart of masks[s] (NULL: all).
typedef struct
{
    int num_steps;
    int iterations[4];
    int restart[4];
    const unsigned char *masks[4];
} schedule_t;

static void run_gpu(batch_pdhg_solver_state_t *state, const schedule_t *schedule)
{
    for (int s = 0; s < schedule->num_steps; ++s)
    {
        batch_run_pdhg_iterations(state, schedule->iterations[s]);
        if (schedule->restart[s])
            batch_perform_restart(state, schedule->masks[s]);
    }
}

static void run_cpu(cpu_reference_t *cpu, const schedule_t *schedule)
{
    for (int s = 0; s < schedule->num_steps; ++s)
    {
        cpu_reference_run(cpu, schedule->iterations[s]);
        if (schedule->restart[s])
            cpu_reference_restart(cpu, schedule->masks[s]);
    }
}

// The GPU batch against the sequential CPU reference on the same schedule.
static void compare_with_cpu(const char *name,
                             const test_lp_t *lp,
                             const batch_lp_problem_t *problem,
                             const schedule_t *schedule,
                             double tolerance)
{
    batch_pdhg_parameters_t params = test_parameters(true);
    batch_pdhg_solver_state_t *state = batch_initialize_solver_state(problem, &params);
    if (!state)
    {
        report(name, false, "batch_initialize_solver_state failed");
        return;
    }
    cpu_reference_t *cpu = cpu_reference_create(lp, &params, batch_get_step_size(state));
    run_gpu(state, schedule);
    run_cpu(cpu, schedule);

    size_t nK = (size_t)lp->n * lp->batch_size, mK = (size_t)lp->m * lp->batch_size;
    double *xg = (double *)malloc(nK * sizeof(double)), *yg = (double *)malloc(mK * sizeof(double));
    double *xc = (double *)malloc(nK * sizeof(double)), *yc = (double *)malloc(mK * sizeof(double));
    batch_get_solution(state, xg, yg);
    cpu_reference_solution(cpu, xc, yc);
    double dx = max_rel_diff(xg, xc, nK), dy = max_rel_diff(yg, yc, mK);
    char detail[256];
    snprintf(detail,
             sizeof(detail),
             "max rel diff x %.2e, y %.2e (tol %.0e, %d iterations)",
             dx,
             dy,
             tolerance,
             batch_get_total_count(state));
    report(name, dx <= tolerance && dy <= tolerance, detail);
    free(xg);
    free(yg);
    free(xc);
    free(yc);
    cpu_reference_free(cpu);
    batch_pdhg_solver_state_free(state);
}

static void test_known_optimum(const test_lp_t *lp)
{
    // From an optimal pair, PDHG stays there; after one window the residuals vanish.
    batch_lp_problem_t problem = make_batch_problem(lp);
    problem.primal_start = lp->x_opt;
    problem.dual_start = lp->y_opt;
    batch_pdhg_parameters_t params = test_parameters(true);
    params.verbose = (g_backend == BATCH_SPMM_FUSED);
    batch_pdhg_solver_state_t *state = batch_initialize_solver_state(&problem, &params);
    batch_run_pdhg_iterations(state, 2);

    batch_residual_t *res = (batch_residual_t *)malloc(lp->batch_size * sizeof(batch_residual_t));
    batch_compute_residual(state, res);
    double worst_res = 0.0, worst_obj = 0.0;
    for (int b = 0; b < lp->batch_size; ++b)
    {
        worst_res = fmax(worst_res, fmax(res[b].relative_primal_residual, res[b].relative_dual_residual));
        worst_res = fmax(worst_res, res[b].relative_objective_gap);
        double scale = 1.0 + fabs(lp->opt_value[b]);
        worst_obj = fmax(worst_obj, fabs(res[b].primal_objective_value - lp->opt_value[b]) / scale);
        worst_obj = fmax(worst_obj, fabs(res[b].dual_objective_value - lp->opt_value[b]) / scale);
    }
    size_t nK = (size_t)lp->n * lp->batch_size, mK = (size_t)lp->m * lp->batch_size;
    double *x = (double *)malloc(nK * sizeof(double)), *y = (double *)malloc(mK * sizeof(double));
    batch_get_solution(state, x, y);
    double dx = max_rel_diff(x, lp->x_opt, nK), dy = max_rel_diff(y, lp->y_opt, mK);
    char detail[256];
    snprintf(detail,
             sizeof(detail),
             "residuals %.2e, objective error %.2e, solution moved x %.2e y %.2e",
             worst_res,
             worst_obj,
             dx,
             dy);
    report(
        "known optimum is a fixed point", worst_res < 1e-12 && worst_obj < 1e-12 && dx < 1e-12 && dy < 1e-12, detail);
    free(x);
    free(y);
    free(res);
    batch_pdhg_solver_state_free(state);
}

static void test_graph_vs_direct(const test_lp_t *lp, const schedule_t *schedule)
{
    batch_lp_problem_t problem = make_batch_problem(lp);
    batch_pdhg_parameters_t pg = test_parameters(true), pd = test_parameters(false);
    batch_pdhg_solver_state_t *g = batch_initialize_solver_state(&problem, &pg);
    batch_pdhg_solver_state_t *d = batch_initialize_solver_state(&problem, &pd);
    run_gpu(g, schedule);
    run_gpu(d, schedule);
    size_t nK = (size_t)lp->n * lp->batch_size, mK = (size_t)lp->m * lp->batch_size;
    double *xg = (double *)malloc(nK * sizeof(double)), *yg = (double *)malloc(mK * sizeof(double));
    double *xd = (double *)malloc(nK * sizeof(double)), *yd = (double *)malloc(mK * sizeof(double));
    batch_get_solution(g, xg, yg);
    batch_get_solution(d, xd, yd);
    double diff = fmax(max_rel_diff(xg, xd, nK), max_rel_diff(yg, yd, mK));
    char detail[128];
    snprintf(detail, sizeof(detail), "max rel diff %.2e", diff);
    report("cuda graph vs direct launches", diff <= 1e-12, detail);
    free(xg);
    free(yg);
    free(xd);
    free(yd);
    batch_pdhg_solver_state_free(g);
    batch_pdhg_solver_state_free(d);
}

// A state set up with the max singular value of an earlier state iterates exactly as that one.
static void test_given_singular_value(const test_lp_t *lp, const schedule_t *schedule)
{
    batch_lp_problem_t problem = make_batch_problem(lp);
    batch_pdhg_parameters_t params = test_parameters(true);
    batch_pdhg_solver_state_t *estimated = batch_initialize_solver_state(&problem, &params);
    params.max_singular_value = batch_get_max_singular_value(estimated);
    batch_pdhg_solver_state_t *given = batch_initialize_solver_state(&problem, &params);
    bool same_step = batch_get_step_size(estimated) == batch_get_step_size(given);
    run_gpu(estimated, schedule);
    run_gpu(given, schedule);
    size_t nK = (size_t)lp->n * lp->batch_size, mK = (size_t)lp->m * lp->batch_size;
    double *xe = (double *)malloc(nK * sizeof(double)), *ye = (double *)malloc(mK * sizeof(double));
    double *xg = (double *)malloc(nK * sizeof(double)), *yg = (double *)malloc(mK * sizeof(double));
    batch_get_solution(estimated, xe, ye);
    batch_get_solution(given, xg, yg);
    double diff = fmax(max_rel_diff(xg, xe, nK), max_rel_diff(yg, ye, mK));
    char detail[160];
    snprintf(detail,
             sizeof(detail),
             "max singular value %.6e, same step size %s, max rel diff %.2e",
             params.max_singular_value,
             same_step ? "yes" : "no",
             diff);
    report("given max singular value", same_step && diff == 0.0, detail);
    free(xe);
    free(ye);
    free(xg);
    free(yg);
    batch_pdhg_solver_state_free(estimated);
    batch_pdhg_solver_state_free(given);
}

static void test_batch_vs_single(const test_lp_t *lp, const schedule_t *schedule)
{
    batch_lp_problem_t problem = make_batch_problem(lp);
    batch_pdhg_parameters_t params = test_parameters(true);
    batch_pdhg_solver_state_t *batch = batch_initialize_solver_state(&problem, &params);
    run_gpu(batch, schedule);
    size_t nK = (size_t)lp->n * lp->batch_size, mK = (size_t)lp->m * lp->batch_size;
    double *xb = (double *)malloc(nK * sizeof(double)), *yb = (double *)malloc(mK * sizeof(double));
    batch_get_solution(batch, xb, yb);
    double *x1 = (double *)malloc(lp->n * sizeof(double)), *y1 = (double *)malloc(lp->m * sizeof(double));

    int instances[3] = {0, 3, lp->batch_size - 1};
    double worst = 0.0;
    for (int t = 0; t < 3; ++t)
    {
        int b = instances[t];
        test_lp_t *one = extract_test_instance(lp, b);
        batch_lp_problem_t p1 = make_batch_problem(one);
        batch_pdhg_solver_state_t *single = batch_initialize_solver_state(&p1, &params);
        run_gpu(single, schedule);
        batch_get_solution(single, x1, y1);
        worst = fmax(worst, max_rel_diff(xb + (size_t)b * lp->n, x1, lp->n));
        worst = fmax(worst, max_rel_diff(yb + (size_t)b * lp->m, y1, lp->m));
        batch_pdhg_solver_state_free(single);
        test_lp_free(one);
    }
    char detail[128];
    snprintf(detail, sizeof(detail), "max rel diff %.2e over instances 0, 3, K-1", worst);
    report("batch vs single instance", worst <= 1e-10, detail);
    free(xb);
    free(yb);
    free(x1);
    free(y1);
    batch_pdhg_solver_state_free(batch);
}

// batch_solve_lp_problem reaches OPTIMAL and the known optimal value of every instance.
static void test_solve_to_optimality(void)
{
    test_lp_t *lp = generate_test_lp(300, 400, 8, 16, 7, 1.0);
    batch_lp_problem_t problem = make_batch_problem(lp);
    batch_pdhg_parameters_t params = test_parameters(true);
    params.termination_criteria.eps_optimal_relative = 1e-8;
    params.termination_criteria.eps_feasible_relative = 1e-8;
    params.termination_criteria.iteration_limit = 200000;
    params.verbose = (g_backend == BATCH_SPMM_FUSED);
    batch_result_t *result = batch_solve_lp_problem(&problem, &params);
    int optimal = 0, min_iter = INT32_MAX, max_iter = 0;
    double worst_err = 0.0;
    for (int b = 0; b < lp->batch_size; ++b)
    {
        optimal += result->termination_reason[b] == BATCH_TERMINATION_REASON_OPTIMAL;
        if (result->iteration_count[b] < min_iter)
            min_iter = result->iteration_count[b];
        if (result->iteration_count[b] > max_iter)
            max_iter = result->iteration_count[b];
        double err = fabs(result->primal_objective_value[b] - lp->opt_value[b]) / (1.0 + fabs(lp->opt_value[b]));
        worst_err = fmax(worst_err, err);
    }
    char detail[192];
    snprintf(detail,
             sizeof(detail),
             "%d/%d optimal at 1e-8, iterations %d..%d, max objective error %.2e",
             optimal,
             lp->batch_size,
             min_iter,
             max_iter,
             worst_err);
    report("solve to optimality", optimal == lp->batch_size && worst_err < 1e-6, detail);
    batch_result_free(result);
    test_lp_free(lp);
}

// Every instance of a batch solve ends where the instance solved alone ends: bitwise with the fused
// backend; cuSPARSE sums in another order, so the same status and agreement to the tolerance.
static void test_solve_batch_vs_single(void)
{
    const double eps = 1e-6;
    test_lp_t *lp = generate_test_lp(200, 300, 6, 8, 3, 1.0);
    batch_lp_problem_t problem = make_batch_problem(lp);
    batch_pdhg_parameters_t params = test_parameters(true);
    params.termination_criteria.eps_optimal_relative = eps;
    params.termination_criteria.eps_feasible_relative = eps;
    batch_result_t *batch = batch_solve_lp_problem(&problem, &params);

    int mismatched_iterations = 0, mismatched_status = 0;
    double worst = 0.0;
    for (int b = 0; b < lp->batch_size; ++b)
    {
        test_lp_t *one = extract_test_instance(lp, b);
        batch_lp_problem_t p1 = make_batch_problem(one);
        batch_result_t *single = batch_solve_lp_problem(&p1, &params);
        mismatched_iterations += single->iteration_count[0] != batch->iteration_count[b];
        mismatched_status += single->termination_reason[0] != batch->termination_reason[b] ||
            batch->termination_reason[b] != BATCH_TERMINATION_REASON_OPTIMAL;
        worst = fmax(worst, max_rel_diff(batch->primal_solution + (size_t)b * lp->n, single->primal_solution, lp->n));
        worst = fmax(worst, max_rel_diff(batch->dual_solution + (size_t)b * lp->m, single->dual_solution, lp->m));
        batch_result_free(single);
        test_lp_free(one);
    }
    char detail[192];
    snprintf(detail,
             sizeof(detail),
             "%d/%d instances with other iterations, %d with other status, max rel diff %.2e",
             mismatched_iterations,
             lp->batch_size,
             mismatched_status,
             worst);
    bool ok = mismatched_status == 0;
    if (g_backend == BATCH_SPMM_FUSED)
        ok = ok && mismatched_iterations == 0 && worst == 0.0;
    else
        ok = ok && worst <= 100.0 * eps;
    report("solve: batch vs single", ok, detail);
    batch_result_free(batch);
    test_lp_free(lp);
}

// Per-instance matrices take the kernel products under either backend: the backends agree bitwise.
static void test_per_instance_cusparse_backend(const schedule_t *schedule)
{
    test_lp_t *lp = generate_test_lp_per_instance(120, 180, 6, 6, 5, 1.0, 0.5);
    batch_lp_problem_t problem = make_batch_problem(lp);
    batch_pdhg_parameters_t params = test_parameters(true);
    batch_pdhg_solver_state_t *cusparse = batch_initialize_solver_state(&problem, &params);
    params.spmm_backend = BATCH_SPMM_FUSED;
    batch_pdhg_solver_state_t *fused = batch_initialize_solver_state(&problem, &params);
    run_gpu(cusparse, schedule);
    run_gpu(fused, schedule);
    double diff = 0.0;
    bool same = same_solve(cusparse, fused, lp, &diff);
    char detail[128];
    snprintf(detail, sizeof(detail), "max rel diff to the fused backend %.2e", diff);
    report("per-instance values, cuSPARSE", same && diff == 0.0, detail);
    batch_pdhg_solver_state_free(cusparse);
    batch_pdhg_solver_state_free(fused);
    test_lp_free(lp);
}

// Per-instance values equal to the shared matrix give its scalings, singular value and iterates.
static void test_per_instance_equal_values(const schedule_t *schedule)
{
    test_lp_t *lp = generate_test_lp(120, 180, 6, 10, 1, 1.0);
    const int K = lp->batch_size;
    double *values = (double *)malloc((size_t)K * lp->nnz * sizeof(double));
    for (int b = 0; b < K; ++b)
        memcpy(values + (size_t)b * lp->nnz, lp->values, lp->nnz * sizeof(double));
    batch_lp_problem_t shared_problem = make_batch_problem(lp);
    batch_lp_problem_t per_instance_problem = shared_problem;
    per_instance_problem.constraint_matrix_values = values;
    per_instance_problem.constraint_matrix_per_instance = true;

    batch_pdhg_parameters_t params = test_parameters(true);
    batch_pdhg_solver_state_t *shared = batch_initialize_solver_state(&shared_problem, &params);
    batch_pdhg_solver_state_t *estimated = batch_initialize_solver_state(&per_instance_problem, &params);
    double sigma = batch_get_max_singular_value(shared);
    double *sigmas = (double *)malloc(K * sizeof(double));
    batch_get_max_singular_values(estimated, sigmas);
    double sigma_diff = 0.0;
    for (int b = 0; b < K; ++b)
        sigma_diff = fmax(sigma_diff, fabs(sigmas[b] / sigma - 1.0));
    char detail[256];
    snprintf(detail, sizeof(detail), "shared %.9e, per instance within %.1e of it", sigma, sigma_diff);
    report("per-instance power iteration", sigma_diff < 1e-6, detail);
    batch_pdhg_solver_state_free(estimated);

    params.max_singular_value = sigma;
    batch_pdhg_solver_state_t *a = batch_initialize_solver_state(&shared_problem, &params);
    batch_pdhg_solver_state_t *b = batch_initialize_solver_state(&per_instance_problem, &params);
    run_gpu(a, schedule);
    run_gpu(b, schedule);
    double diff = 0.0;
    bool same = same_solve(a, b, lp, &diff);
    snprintf(detail, sizeof(detail), "max rel diff %.2e after %d iterations", diff, batch_get_total_count(a));
    report("per-instance equal values: iterates", same && diff == 0.0, detail);
    batch_pdhg_solver_state_free(a);
    batch_pdhg_solver_state_free(b);

    params.termination_criteria.eps_optimal_relative = 1e-6;
    params.termination_criteria.eps_feasible_relative = 1e-6;
    batch_result_t *ra = batch_solve_lp_problem(&shared_problem, &params);
    batch_result_t *rb = batch_solve_lp_problem(&per_instance_problem, &params);
    int other = 0;
    for (int k = 0; k < K; ++k)
        other +=
            ra->iteration_count[k] != rb->iteration_count[k] || ra->termination_reason[k] != rb->termination_reason[k];
    diff = fmax(max_rel_diff(ra->primal_solution, rb->primal_solution, (size_t)lp->n * K),
                max_rel_diff(ra->dual_solution, rb->dual_solution, (size_t)lp->m * K));
    diff = fmax(diff, max_rel_diff(ra->reduced_cost, rb->reduced_cost, (size_t)lp->n * K));
    snprintf(
        detail, sizeof(detail), "%d/%d instances with other iterations or status, max rel diff %.2e", other, K, diff);
    report("per-instance equal values: solve", other == 0 && diff == 0.0, detail);
    batch_result_free(ra);
    batch_result_free(rb);
    free(sigmas);
    free(values);
    test_lp_free(lp);
}

// Every instance of a per-instance batch follows the instance solved alone, bit for bit.
static void test_per_instance_vs_single(const schedule_t *schedule)
{
    test_lp_t *lp = generate_test_lp_per_instance(200, 300, 6, 8, 3, 1.0, 1.0);
    const int K = lp->batch_size, n = lp->n, m = lp->m;
    batch_lp_problem_t problem = make_batch_problem(lp);
    batch_pdhg_parameters_t params = test_parameters(true);
    batch_pdhg_solver_state_t *batch = batch_initialize_solver_state(&problem, &params);
    double *sigmas = (double *)malloc(K * sizeof(double));
    batch_get_max_singular_values(batch, sigmas);
    double sigma_min = sigmas[0], sigma_max = sigmas[0];
    for (int b = 1; b < K; ++b)
    {
        sigma_min = fmin(sigma_min, sigmas[b]);
        sigma_max = fmax(sigma_max, sigmas[b]);
    }
    run_gpu(batch, schedule);
    double *xb = (double *)malloc((size_t)n * K * sizeof(double)),
           *yb = (double *)malloc((size_t)m * K * sizeof(double));
    batch_get_solution(batch, xb, yb);
    double *x1 = (double *)malloc(n * sizeof(double)), *y1 = (double *)malloc(m * sizeof(double));
    double worst = 0.0, sigma_err = 0.0;
    for (int b = 0; b < K; ++b)
    {
        test_lp_t *one = extract_test_instance(lp, b);
        batch_lp_problem_t p1 = make_batch_problem(one);
        // the power iteration of the batch of one (cuSPARSE SpMV) estimates the same value
        batch_pdhg_parameters_t single_params = test_parameters(true);
        batch_pdhg_solver_state_t *estimated = batch_initialize_solver_state(&p1, &single_params);
        sigma_err = fmax(sigma_err, fabs(batch_get_max_singular_value(estimated) / sigmas[b] - 1.0));
        batch_pdhg_solver_state_free(estimated);
        single_params.max_singular_value = sigmas[b];
        batch_pdhg_solver_state_t *single = batch_initialize_solver_state(&p1, &single_params);
        run_gpu(single, schedule);
        batch_get_solution(single, x1, y1);
        worst = fmax(worst, max_rel_diff(xb + (size_t)b * n, x1, n));
        worst = fmax(worst, max_rel_diff(yb + (size_t)b * m, y1, m));
        batch_pdhg_solver_state_free(single);
        test_lp_free(one);
    }
    char detail[256];
    snprintf(detail,
             sizeof(detail),
             "singular values %.3e..%.3e (single estimates within %.1e), max rel diff %.2e",
             sigma_min,
             sigma_max,
             sigma_err,
             worst);
    report("per-instance vs single: iterates", worst == 0.0 && sigma_err < 1e-6, detail);
    batch_pdhg_solver_state_free(batch);

    // batch_optimize: same iterations, status and solution, bit for bit
    params.termination_criteria.eps_optimal_relative = 1e-6;
    params.termination_criteria.eps_feasible_relative = 1e-6;
    batch = batch_initialize_solver_state(&problem, &params);
    batch_optimize(batch, &params);
    batch_termination_reason_t *reason = (batch_termination_reason_t *)malloc(K * sizeof(batch_termination_reason_t));
    int *count = (int *)malloc(K * sizeof(int));
    batch_get_termination_reason(batch, reason);
    batch_get_iteration_count(batch, count);
    batch_get_solution(batch, xb, yb);
    int other = 0, optimal = 0;
    worst = 0.0;
    double worst_obj = 0.0;
    for (int b = 0; b < K; ++b)
    {
        test_lp_t *one = extract_test_instance(lp, b);
        batch_lp_problem_t p1 = make_batch_problem(one);
        batch_pdhg_parameters_t single_params = params;
        single_params.max_singular_value = sigmas[b];
        batch_result_t *single = batch_solve_lp_problem(&p1, &single_params);
        other += single->iteration_count[0] != count[b] || single->termination_reason[0] != reason[b];
        optimal += reason[b] == BATCH_TERMINATION_REASON_OPTIMAL;
        worst = fmax(worst, max_rel_diff(xb + (size_t)b * n, single->primal_solution, n));
        worst = fmax(worst, max_rel_diff(yb + (size_t)b * m, single->dual_solution, m));
        worst_obj = fmax(worst_obj,
                         fabs(single->primal_objective_value[0] - lp->opt_value[b]) / (1.0 + fabs(lp->opt_value[b])));
        batch_result_free(single);
        test_lp_free(one);
    }
    snprintf(detail,
             sizeof(detail),
             "%d/%d optimal, %d with other iterations or status, max rel diff %.2e, objective error %.1e",
             optimal,
             K,
             other,
             worst,
             worst_obj);
    report("per-instance vs single: solve", other == 0 && optimal == K && worst == 0.0 && worst_obj < 1e-4, detail);
    free(reason);
    free(count);
    free(xb);
    free(yb);
    free(x1);
    free(y1);
    free(sigmas);
    batch_pdhg_solver_state_free(batch);
    test_lp_free(lp);
}

// The known optimum of every per-instance LP is a fixed point, and a solve at 1e-8 reaches it.
static void test_per_instance_optimality(void)
{
    test_lp_t *lp = generate_test_lp_per_instance(300, 400, 8, 16, 7, 1.0, 0.5);
    const int K = lp->batch_size;
    batch_lp_problem_t problem = make_batch_problem(lp);
    problem.primal_start = lp->x_opt;
    problem.dual_start = lp->y_opt;
    batch_pdhg_parameters_t params = test_parameters(true);
    batch_pdhg_solver_state_t *state = batch_initialize_solver_state(&problem, &params);
    batch_run_pdhg_iterations(state, 2);
    batch_residual_t *res = (batch_residual_t *)malloc(K * sizeof(batch_residual_t));
    batch_compute_residual(state, res);
    double worst_res = 0.0;
    for (int b = 0; b < K; ++b)
    {
        worst_res = fmax(worst_res, fmax(res[b].relative_primal_residual, res[b].relative_dual_residual));
        worst_res = fmax(worst_res, res[b].relative_objective_gap);
    }
    char detail[256];
    snprintf(detail, sizeof(detail), "residuals at the known optima %.2e", worst_res);
    report("per-instance known optimum", worst_res < 1e-12, detail);
    free(res);
    batch_pdhg_solver_state_free(state);

    problem.primal_start = NULL;
    problem.dual_start = NULL;
    params.termination_criteria.eps_optimal_relative = 1e-8;
    params.termination_criteria.eps_feasible_relative = 1e-8;
    params.termination_criteria.iteration_limit = 400000;
    params.verbose = true;
    batch_result_t *result = batch_solve_lp_problem(&problem, &params);
    int optimal = 0;
    double worst_err = 0.0;
    for (int b = 0; b < K; ++b)
    {
        optimal += result->termination_reason[b] == BATCH_TERMINATION_REASON_OPTIMAL;
        worst_err = fmax(worst_err,
                         fabs(result->primal_objective_value[b] - lp->opt_value[b]) / (1.0 + fabs(lp->opt_value[b])));
    }
    snprintf(detail, sizeof(detail), "%d/%d optimal at 1e-8, max objective error %.2e", optimal, K, worst_err);
    report("per-instance solve to optimality", optimal == K && worst_err < 1e-6, detail);
    batch_result_free(result);
    test_lp_free(lp);
}

// Per-instance values: a primal and a dual infeasible instance are detected as when solved alone.
static void test_per_instance_infeasibility(void)
{
    test_lp_t *lp = generate_test_lp_per_instance(120, 180, 6, 6, 11, 1.0, 0.5);
    const int n = lp->n, m = lp->m, K = lp->batch_size;
    const double *values1 = lp->values + (size_t)1 * lp->nnz, *values2 = lp->values + (size_t)2 * lp->nnz;
    for (int j = 0; j < n; ++j)
    {
        lp->lv[(size_t)1 * n + j] = 0.0;
        lp->uv[(size_t)1 * n + j] = 10.0;
    }
    double row_max = 0.0;
    for (int p = lp->row_ptr[0]; p < lp->row_ptr[1]; ++p)
        row_max += fmax(values1[p], 0.0) * 10.0;
    lp->lc[(size_t)1 * m] = row_max + 1.0;
    lp->uc[(size_t)1 * m] = INFINITY;
    const double *x2 = lp->x_opt + (size_t)2 * n;
    for (int j = 0; j < n; ++j)
    {
        lp->lv[(size_t)2 * n + j] = -INFINITY;
        lp->uv[(size_t)2 * n + j] = INFINITY;
    }
    for (int i = 0; i < m; ++i)
    {
        double ax = 0.0;
        for (int p = lp->row_ptr[i]; p < lp->row_ptr[i + 1]; ++p)
            ax += values2[p] * x2[lp->col_ind[p]];
        lp->lc[(size_t)2 * m + i] = ax;
        lp->uc[(size_t)2 * m + i] = ax;
    }
    batch_lp_problem_t problem = make_batch_problem(lp);
    batch_pdhg_parameters_t params = test_parameters(true);
    params.termination_criteria.eps_optimal_relative = 1e-6;
    params.termination_criteria.eps_feasible_relative = 1e-6;
    params.infeasibility_detection = BATCH_INFEASIBILITY_DETECTION_ON;
    params.termination_criteria.iteration_limit = 100000;
    batch_pdhg_solver_state_t *batch = batch_initialize_solver_state(&problem, &params);
    double *sigmas = (double *)malloc(K * sizeof(double));
    batch_get_max_singular_values(batch, sigmas);
    batch_pdhg_solver_state_free(batch);
    batch_result_t *result = batch_solve_lp_problem(&problem, &params);
    bool ok = result->termination_reason[1] == BATCH_TERMINATION_REASON_PRIMAL_INFEASIBLE &&
        result->termination_reason[2] == BATCH_TERMINATION_REASON_DUAL_INFEASIBLE;
    int other = 0;
    for (int b = 0; b < K; ++b)
    {
        test_lp_t *one = extract_test_instance(lp, b);
        batch_lp_problem_t p1 = make_batch_problem(one);
        batch_pdhg_parameters_t single_params = params;
        single_params.max_singular_value = sigmas[b];
        batch_result_t *single = batch_solve_lp_problem(&p1, &single_params);
        other += single->termination_reason[0] != result->termination_reason[b] ||
            single->iteration_count[0] != result->iteration_count[b] ||
            single->dual_ray_objective[0] != result->dual_ray_objective[b] ||
            single->primal_ray_linear_objective[0] != result->primal_ray_linear_objective[b];
        batch_result_free(single);
        test_lp_free(one);
    }
    char detail[256];
    snprintf(detail,
             sizeof(detail),
             "#1 %s after %d, #2 %s after %d, %d/%d instances differ from alone",
             batch_termination_reason_to_string(result->termination_reason[1]),
             result->iteration_count[1],
             batch_termination_reason_to_string(result->termination_reason[2]),
             result->iteration_count[2],
             other,
             K);
    report("per-instance infeasibility", ok && other == 0, detail);
    batch_result_free(result);
    free(sigmas);
    test_lp_free(lp);
}

// Common data passed once (one column) and as batch_size copies give the same iterates and solve,
// also after updates to per-instance constraint bounds and back.
static void test_common_data(const schedule_t *schedule, bool per_instance_matrix)
{
    test_lp_t *lp = per_instance_matrix ? generate_test_lp_per_instance(120, 180, 6, 6, 9, 1.0, 0.5)
                                        : generate_test_lp(120, 180, 6, 6, 9, 1.0);
    const int K = lp->batch_size, n = lp->n, m = lp->m;
    for (int b = 1; b < K; ++b)
    {
        memcpy(lp->c + (size_t)b * n, lp->c, n * sizeof(double));
        memcpy(lp->lv + (size_t)b * n, lp->lv, n * sizeof(double));
        memcpy(lp->uv + (size_t)b * n, lp->uv, n * sizeof(double));
        memcpy(lp->lc + (size_t)b * m, lp->lc, m * sizeof(double));
        memcpy(lp->uc + (size_t)b * m, lp->uc, m * sizeof(double));
    }
    batch_lp_problem_t copies = make_batch_problem(lp);
    batch_lp_problem_t common = copies;
    common.objective_vector_shared = true;
    common.variable_bounds_shared = true;
    common.constraint_bounds_shared = true;

    batch_pdhg_parameters_t params = test_parameters(true);
    params.termination_criteria.eps_optimal_relative = 1e-6;
    params.termination_criteria.eps_feasible_relative = 1e-6;
    params.termination_criteria.iteration_limit = 20000;
    batch_pdhg_solver_state_t *a = batch_initialize_solver_state(&common, &params);
    batch_pdhg_solver_state_t *b = batch_initialize_solver_state(&copies, &params);
    run_gpu(a, schedule);
    run_gpu(b, schedule);
    double diff_iterates = 0.0, diff_update = 0.0, diff_solve = 0.0;
    bool same = same_solve(a, b, lp, &diff_iterates);

    // per-instance bounds, then common bounds again, with more iterations after each
    double *lower = (double *)malloc((size_t)m * K * sizeof(double));
    double *upper = (double *)malloc((size_t)m * K * sizeof(double));
    for (int k = 0; k < K; ++k)
    {
        for (int i = 0; i < m; ++i)
        {
            lower[(size_t)k * m + i] = lp->lc[i] - 0.25 * (k + 1);
            upper[(size_t)k * m + i] = lp->uc[i] + 0.25 * (k + 1);
        }
    }
    int err =
        batch_update_constraint_bounds(a, lower, upper, false) + batch_update_constraint_bounds(b, lower, upper, false);
    run_gpu(a, schedule);
    run_gpu(b, schedule);
    double diff_per_instance = 0.0;
    same = same_solve(a, b, lp, &diff_per_instance) && same;
    err +=
        batch_update_constraint_bounds(a, lower, upper, true) + batch_update_constraint_bounds(b, lower, upper, true);
    run_gpu(a, schedule);
    run_gpu(b, schedule);
    same = same_solve(a, b, lp, &diff_update) && same;

    batch_optimize(a, &params);
    batch_optimize(b, &params);
    same = same_solve(a, b, lp, &diff_solve) && same;
    char detail[256];
    snprintf(detail,
             sizeof(detail),
             "max rel diff: iterates %.1e, after per-instance bounds %.1e, after common bounds %.1e, solve %.1e",
             diff_iterates,
             diff_per_instance,
             diff_update,
             diff_solve);
    report(per_instance_matrix ? "common data, per-instance matrix" : "common data equals copies",
           same && err == 0 && diff_iterates == 0.0 && diff_per_instance == 0.0 && diff_update == 0.0 &&
               diff_solve == 0.0,
           detail);
    free(lower);
    free(upper);
    batch_pdhg_solver_state_free(a);
    batch_pdhg_solver_state_free(b);
    test_lp_free(lp);
}

// After Pock-Chambolle scaling the power iteration estimates at most 1, and
// BATCH_SV_POCK_CHAMBOLLE_BOUND still solves.
static void test_pock_chambolle_bound(bool per_instance_matrix)
{
    test_lp_t *lp = per_instance_matrix ? generate_test_lp_per_instance(120, 180, 6, 6, 13, 1.0, 1.0)
                                        : generate_test_lp(120, 180, 6, 6, 13, 1.0);
    const int K = lp->batch_size;
    batch_lp_problem_t problem = make_batch_problem(lp);
    batch_pdhg_parameters_t params = test_parameters(true);
    batch_pdhg_solver_state_t *estimated = batch_initialize_solver_state(&problem, &params);
    double *sigma = (double *)malloc(K * sizeof(double)), *steps = (double *)malloc(K * sizeof(double));
    batch_get_max_singular_values(estimated, sigma);
    double sigma_max = 0.0;
    for (int b = 0; b < K; ++b)
        sigma_max = fmax(sigma_max, sigma[b]);
    batch_pdhg_solver_state_free(estimated);

    params.sv_estimate = BATCH_SV_POCK_CHAMBOLLE_BOUND;
    params.termination_criteria.eps_optimal_relative = 1e-6;
    params.termination_criteria.eps_feasible_relative = 1e-6;
    batch_pdhg_solver_state_t *bound = batch_initialize_solver_state(&problem, &params);
    batch_get_max_singular_values(bound, sigma);
    batch_get_step_sizes(bound, steps);
    bool ones = true;
    for (int b = 0; b < K; ++b)
        ones = ones && sigma[b] == 1.0 && steps[b] == 0.998;
    batch_optimize(bound, &params);
    batch_termination_reason_t *reason = (batch_termination_reason_t *)malloc(K * sizeof(batch_termination_reason_t));
    batch_get_termination_reason(bound, reason);
    int optimal = 0;
    for (int b = 0; b < K; ++b)
        optimal += reason[b] == BATCH_TERMINATION_REASON_OPTIMAL;
    char detail[192];
    snprintf(detail,
             sizeof(detail),
             "power iteration at most %.6f, bound 1 for all: %s, %d/%d optimal",
             sigma_max,
             ones ? "yes" : "NO",
             optimal,
             K);
    report(per_instance_matrix ? "Pock-Chambolle bound, per instance" : "Pock-Chambolle bound",
           sigma_max <= 1.0 + 1e-12 && ones && optimal == K,
           detail);
    free(reason);
    free(sigma);
    free(steps);
    batch_pdhg_solver_state_free(bound);
    test_lp_free(lp);
}

static void run_per_instance_tests(const schedule_t *schedule)
{
    if (g_backend != BATCH_SPMM_FUSED)
    {
        test_per_instance_cusparse_backend(schedule);
        return;
    }
    test_per_instance_equal_values(schedule);
    test_per_instance_vs_single(schedule);
    test_per_instance_optimality();
    test_per_instance_infeasibility();
}

static void run_common_data_tests(const schedule_t *schedule)
{
    test_common_data(schedule, false);
    test_common_data(schedule, true);
    test_pock_chambolle_bound(false);
    test_pock_chambolle_bound(true);
}

static void test_iteration_limit(void)
{
    test_lp_t *lp = generate_test_lp(120, 180, 6, 6, 5, 1.0);
    batch_lp_problem_t problem = make_batch_problem(lp);
    batch_pdhg_parameters_t params = test_parameters(true);
    params.termination_criteria.eps_optimal_relative = 1e-14;
    params.termination_criteria.eps_feasible_relative = 1e-14;
    params.termination_criteria.iteration_limit = 600;
    batch_result_t *result = batch_solve_lp_problem(&problem, &params);
    bool ok = result->total_count == 600;
    for (int b = 0; b < lp->batch_size; ++b)
    {
        ok = ok && result->termination_reason[b] == BATCH_TERMINATION_REASON_ITERATION_LIMIT &&
            result->iteration_count[b] == 600;
    }
    char detail[128];
    snprintf(detail,
             sizeof(detail),
             "total %d iterations, status %s",
             result->total_count,
             batch_termination_reason_to_string(result->termination_reason[0]));
    report("iteration limit", ok, detail);
    batch_result_free(result);
    test_lp_free(lp);
}

// batch_optimize from the iterates of an earlier call: a loose solve, then a tight one.
static void test_optimize_warm_start(void)
{
    test_lp_t *lp = generate_test_lp(200, 300, 6, 8, 9, 1.0);
    batch_lp_problem_t problem = make_batch_problem(lp);
    batch_pdhg_parameters_t params = test_parameters(true);
    batch_pdhg_solver_state_t *state = batch_initialize_solver_state(&problem, &params);
    params.termination_criteria.eps_optimal_relative = 1e-4;
    params.termination_criteria.eps_feasible_relative = 1e-4;
    batch_optimize(state, &params);
    int loose = batch_get_total_count(state);
    params.termination_criteria.eps_optimal_relative = 1e-7;
    params.termination_criteria.eps_feasible_relative = 1e-7;
    batch_optimize(state, &params);
    int tight = batch_get_total_count(state);

    batch_termination_reason_t *reason =
        (batch_termination_reason_t *)malloc(lp->batch_size * sizeof(batch_termination_reason_t));
    batch_get_termination_reason(state, reason);
    batch_residual_t *res = (batch_residual_t *)malloc(lp->batch_size * sizeof(batch_residual_t));
    batch_compute_residual(state, res);
    int optimal = 0;
    double worst = 0.0;
    for (int b = 0; b < lp->batch_size; ++b)
    {
        optimal += reason[b] == BATCH_TERMINATION_REASON_OPTIMAL;
        worst = fmax(
            worst,
            fmax(res[b].relative_objective_gap, fmax(res[b].relative_primal_residual, res[b].relative_dual_residual)));
    }
    char detail[160];
    snprintf(detail,
             sizeof(detail),
             "1e-4 in %d iterations, then 1e-7 in %d more: %d/%d optimal, max residual %.1e",
             loose,
             tight,
             optimal,
             lp->batch_size,
             worst);
    report("optimize warm start", optimal == lp->batch_size && worst < 1e-7, detail);
    free(reason);
    free(res);
    batch_pdhg_solver_state_free(state);
    test_lp_free(lp);
}

// A primal infeasible instance (1), a dual infeasible one (2) and feasible ones in one batch.
static void test_infeasibility_detection(void)
{
    test_lp_t *lp = generate_test_lp(120, 180, 6, 6, 11, 1.0);
    const int n = lp->n, m = lp->m;

    // instance 1: x in [0, 10]^n, and row 0 needs more than its maximum over the box
    double *lv = lp->lv + (size_t)1 * n, *uv = lp->uv + (size_t)1 * n;
    for (int j = 0; j < n; ++j)
    {
        lv[j] = 0.0;
        uv[j] = 10.0;
    }
    double row_max = 0.0;
    for (int p = lp->row_ptr[0]; p < lp->row_ptr[1]; ++p)
        row_max += fmax(lp->values[p], 0.0) * 10.0;
    lp->lc[(size_t)1 * m] = row_max + 1.0;
    lp->uc[(size_t)1 * m] = INFINITY;

    // instance 2: free variables and A x = A x*; with m < n the LP is unbounded
    const double *x2 = lp->x_opt + (size_t)2 * n;
    for (int j = 0; j < n; ++j)
    {
        lp->lv[(size_t)2 * n + j] = -INFINITY;
        lp->uv[(size_t)2 * n + j] = INFINITY;
    }
    for (int i = 0; i < m; ++i)
    {
        double ax = 0.0;
        for (int p = lp->row_ptr[i]; p < lp->row_ptr[i + 1]; ++p)
            ax += lp->values[p] * x2[lp->col_ind[p]];
        lp->lc[(size_t)2 * m + i] = ax;
        lp->uc[(size_t)2 * m + i] = ax;
    }

    batch_lp_problem_t problem = make_batch_problem(lp);
    batch_pdhg_parameters_t params = test_parameters(true);
    params.termination_criteria.eps_optimal_relative = 1e-6;
    params.termination_criteria.eps_feasible_relative = 1e-6;

    // ON: at every check, as cuPDLPx, so the two instances stop early
    params.infeasibility_detection = BATCH_INFEASIBILITY_DETECTION_ON;
    params.termination_criteria.iteration_limit = 100000;
    params.verbose = (g_backend == BATCH_SPMM_FUSED);
    batch_result_t *on = batch_solve_lp_problem(&problem, &params);
    bool ok = on->termination_reason[1] == BATCH_TERMINATION_REASON_PRIMAL_INFEASIBLE &&
        on->dual_ray_objective[1] > 0.0 && on->termination_reason[2] == BATCH_TERMINATION_REASON_DUAL_INFEASIBLE &&
        on->primal_ray_linear_objective[2] < 0.0;
    int optimal = 0, max_other_iterations = 0;
    double worst_err = 0.0;
    for (int b = 0; b < lp->batch_size; ++b)
    {
        if (b == 1 || b == 2)
            continue;
        optimal += on->termination_reason[b] == BATCH_TERMINATION_REASON_OPTIMAL;
        max_other_iterations =
            on->iteration_count[b] > max_other_iterations ? on->iteration_count[b] : max_other_iterations;
        worst_err =
            fmax(worst_err, fabs(on->primal_objective_value[b] - lp->opt_value[b]) / (1.0 + fabs(lp->opt_value[b])));
    }
    ok = ok && optimal == lp->batch_size - 2 && worst_err < 1e-4;
    char detail[256];
    snprintf(detail,
             sizeof(detail),
             "#1 %s after %d (ray objective %.2e), #2 %s after %d (ray objective %.2e), %d/%d others optimal",
             batch_termination_reason_to_string(on->termination_reason[1]),
             on->iteration_count[1],
             on->dual_ray_objective[1],
             batch_termination_reason_to_string(on->termination_reason[2]),
             on->iteration_count[2],
             on->primal_ray_linear_objective[2],
             optimal,
             lp->batch_size - 2);
    report("infeasibility detection on", ok, detail);

    // FINAL: the two instances are tested at the limit; the others stop as above
    batch_set_default_parameters(&params);
    params.device = g_device;
    params.spmm_backend = g_backend;
    params.termination_criteria.eps_optimal_relative = 1e-6;
    params.termination_criteria.eps_feasible_relative = 1e-6;
    const int limit = max_other_iterations + 2000;
    params.termination_criteria.iteration_limit = limit;
    batch_result_t *final_result = batch_solve_lp_problem(&problem, &params);
    ok = params.infeasibility_detection == BATCH_INFEASIBILITY_DETECTION_FINAL &&
        final_result->termination_reason[1] == BATCH_TERMINATION_REASON_PRIMAL_INFEASIBLE &&
        final_result->termination_reason[2] == BATCH_TERMINATION_REASON_DUAL_INFEASIBLE &&
        final_result->iteration_count[1] == final_result->total_count &&
        final_result->iteration_count[2] == final_result->total_count && final_result->total_count >= limit;
    int same = 0;
    for (int b = 0; b < lp->batch_size; ++b)
    {
        if (b == 1 || b == 2)
            continue;
        same += final_result->termination_reason[b] == on->termination_reason[b] &&
            final_result->iteration_count[b] == on->iteration_count[b] &&
            final_result->primal_objective_value[b] == on->primal_objective_value[b];
    }
    ok = ok && same == lp->batch_size - 2;
    snprintf(detail,
             sizeof(detail),
             "#1 %s, #2 %s at the limit %d, %d/%d others as with ON",
             batch_termination_reason_to_string(final_result->termination_reason[1]),
             batch_termination_reason_to_string(final_result->termination_reason[2]),
             final_result->total_count,
             same,
             lp->batch_size - 2);
    report("infeasibility detection final", ok, detail);
    batch_result_free(final_result);
    batch_result_free(on);

    // OFF: the two instances run into the iteration limit
    params.infeasibility_detection = BATCH_INFEASIBILITY_DETECTION_OFF;
    params.termination_criteria.iteration_limit = 4000;
    batch_result_t *off = batch_solve_lp_problem(&problem, &params);
    ok = off->termination_reason[1] == BATCH_TERMINATION_REASON_ITERATION_LIMIT &&
        off->termination_reason[2] == BATCH_TERMINATION_REASON_ITERATION_LIMIT;
    snprintf(detail,
             sizeof(detail),
             "#1 %s, #2 %s",
             batch_termination_reason_to_string(off->termination_reason[1]),
             batch_termination_reason_to_string(off->termination_reason[2]));
    report("infeasibility detection off", ok, detail);
    batch_result_free(off);
    test_lp_free(lp);
}

// A solve in several batch_iterate calls follows the iterates of one batch_optimize call.
static void test_iterate_in_calls(void)
{
    test_lp_t *lp = generate_test_lp(200, 300, 6, 8, 3, 1.0);
    batch_lp_problem_t problem = make_batch_problem(lp);
    batch_pdhg_parameters_t params = test_parameters(true);
    params.termination_criteria.eps_optimal_relative = 1e-6;
    params.termination_criteria.eps_feasible_relative = 1e-6;

    // with the termination test, alternately one and three windows per call
    batch_pdhg_solver_state_t *one = batch_initialize_solver_state(&problem, &params);
    batch_optimize(one, &params);
    batch_pdhg_solver_state_t *calls = batch_initialize_solver_state(&problem, &params);
    int num_calls = 1;
    while (batch_iterate(calls, &params, num_calls % 2 ? 200 : 600, true) > 0)
        ++num_calls;
    double diff = 0.0;
    bool ok = same_solve(one, calls, lp, &diff) && diff == 0.0;
    char detail[160];
    snprintf(detail,
             sizeof(detail),
             "with termination: %d calls, %d iterations, max rel diff %.2e",
             num_calls,
             batch_get_total_count(calls),
             diff);
    report("iterate in calls", ok, detail);
    batch_pdhg_solver_state_free(one);
    batch_pdhg_solver_state_free(calls);

    // without the termination test: ten calls against one batch_optimize with iteration limit 2000
    params.termination_criteria.eps_optimal_relative = 1e-14;
    params.termination_criteria.eps_feasible_relative = 1e-14;
    params.termination_criteria.iteration_limit = 2000;
    batch_pdhg_solver_state_t *limited = batch_initialize_solver_state(&problem, &params);
    batch_optimize(limited, &params);
    batch_pdhg_solver_state_t *free_run = batch_initialize_solver_state(&problem, &params);
    int active = 0;
    for (int c = 0; c < 10; ++c)
        active = batch_iterate(free_run, &params, 200, false);
    const int K = lp->batch_size;
    size_t nK = (size_t)lp->n * K, mK = (size_t)lp->m * K;
    double *x1 = malloc(nK * sizeof(double)), *y1 = malloc(mK * sizeof(double));
    double *x2 = malloc(nK * sizeof(double)), *y2 = malloc(mK * sizeof(double));
    batch_get_solution(limited, x1, y1);
    batch_get_solution(free_run, x2, y2);
    diff = fmax(max_rel_diff(x1, x2, nK), max_rel_diff(y1, y2, mK));
    ok = diff == 0.0 && active == K && batch_get_total_count(free_run) == 2000;
    snprintf(detail, sizeof(detail), "without termination: %d active after 10 calls, max rel diff %.2e", active, diff);
    report("iterate without termination", ok, detail);
    free(x1);
    free(y1);
    free(x2);
    free(y2);
    batch_pdhg_solver_state_free(limited);
    batch_pdhg_solver_state_free(free_run);
    test_lp_free(lp);
}

static bool same_residuals(batch_pdhg_solver_state_t *a, batch_pdhg_solver_state_t *b, int batch_size)
{
    batch_residual_t *ra = malloc(batch_size * sizeof(*ra)), *rb = malloc(batch_size * sizeof(*rb));
    batch_compute_residual(a, ra);
    batch_compute_residual(b, rb);
    bool same = memcmp(ra, rb, batch_size * sizeof(*ra)) == 0;
    free(ra);
    free(rb);
    return same;
}

// New data and a new start give the iterates of a setup with them (bound-objective rescaling off, so
// that the scaling depends on the matrix only): common data to per-instance data, then back.
static void test_updates_equal_setup(const schedule_t *schedule, bool per_instance_matrix)
{
    test_lp_t *lp = per_instance_matrix ? generate_test_lp_per_instance(120, 180, 6, 6, 17, 1.0, 0.5)
                                        : generate_test_lp(120, 180, 6, 6, 17, 1.0);
    const int K = lp->batch_size;
    const size_t nK = (size_t)lp->n * K, mK = (size_t)lp->m * K;
    double *c = malloc(nK * sizeof(double)), *lv = malloc(nK * sizeof(double)), *uv = malloc(nK * sizeof(double));
    double *lc = malloc(mK * sizeof(double)), *uc = malloc(mK * sizeof(double));
    double *x0 = malloc(nK * sizeof(double)), *y0 = malloc(mK * sizeof(double)), *w = malloc(K * sizeof(double));
    for (size_t i = 0; i < nK; ++i)
    {
        c[i] = lp->c[i] + 0.1 * sin((double)i);
        lv[i] = lp->lv[i] - 0.5;
        uv[i] = lp->uv[i] + 0.5;
        x0[i] = 0.9 * lp->x_opt[i];
    }
    for (size_t i = 0; i < mK; ++i)
    {
        lc[i] = lp->lc[i] - 0.25;
        uc[i] = lp->uc[i] + 0.25;
        y0[i] = 0.9 * lp->y_opt[i];
    }
    for (int b = 0; b < K; ++b)
        w[b] = 0.5 + 0.25 * b;

    batch_pdhg_parameters_t params = test_parameters(true);
    params.bound_objective_rescaling = false;
    batch_lp_problem_t problem = make_batch_problem(lp);
    problem.objective_vector_shared = true;
    problem.variable_bounds_shared = true;
    problem.constraint_bounds_shared = true;
    batch_pdhg_solver_state_t *a = batch_initialize_solver_state(&problem, &params);
    run_gpu(a, schedule);

    double diff[2] = {0.0, 0.0};
    bool same = true;
    int err = 0;
    for (int step = 0; step < 2; ++step)
    {
        // per-instance data, then the vectors of instance 0 for every instance
        const bool shared = step == 1;
        batch_lp_problem_t updated = make_batch_problem(lp);
        updated.objective_vector = c;
        updated.variable_lower_bound = lv;
        updated.variable_upper_bound = uv;
        updated.constraint_lower_bound = lc;
        updated.constraint_upper_bound = uc;
        updated.objective_vector_shared = shared;
        updated.variable_bounds_shared = shared;
        updated.constraint_bounds_shared = shared;
        updated.primal_start = x0;
        updated.dual_start = y0;
        err += batch_update_objective_vector(a, c, shared);
        err += batch_update_variable_bounds(a, lv, uv, shared);
        err += batch_update_constraint_bounds(a, lc, uc, shared);
        err += batch_set_start(a, x0, y0);
        batch_set_primal_weight(a, w);
        batch_pdhg_solver_state_t *b = batch_initialize_solver_state(&updated, &params);
        batch_set_primal_weight(b, w);
        run_gpu(a, schedule);
        run_gpu(b, schedule);
        same = same_solve(a, b, lp, &diff[step]) && same_residuals(a, b, K) && same;
        batch_pdhg_solver_state_free(b);
    }
    char detail[160];
    snprintf(detail, sizeof(detail), "max rel diff: per-instance data %.1e, common data %.1e", diff[0], diff[1]);
    report(per_instance_matrix ? "updates equal setup, per-inst. matrix" : "updates equal setup",
           same && err == 0 && diff[0] == 0.0 && diff[1] == 0.0,
           detail);
    free(c);
    free(lv);
    free(uv);
    free(lc);
    free(uc);
    free(x0);
    free(y0);
    free(w);
    batch_pdhg_solver_state_free(a);
    test_lp_free(lp);
}

// Optimize, change the objective and the variable bounds so that the known optimal pair stays optimal
// with a new value, and optimize again from the iterates.
static void test_update_optimality(bool per_instance_matrix)
{
    test_lp_t *lp = per_instance_matrix ? generate_test_lp_per_instance(300, 400, 8, 16, 7, 1.0, 0.5)
                                        : generate_test_lp(200, 300, 6, 8, 19, 1.0);
    const int K = lp->batch_size, n = lp->n;
    const size_t nK = (size_t)n * K;
    double *c = malloc(nK * sizeof(double)), *lv = malloc(nK * sizeof(double)), *uv = malloc(nK * sizeof(double));
    double *value = malloc(K * sizeof(double));
    for (int b = 0; b < K; ++b)
    {
        value[b] = 0.0;
        for (int j = 0; j < n; ++j)
        {
            size_t i = (size_t)b * n + j;
            double x = lp->x_opt[i];
            bool at_lower = x == lp->lv[i], at_upper = x == lp->uv[i];
            // the reduced cost keeps its sign; bounds away from x widen
            c[i] = lp->c[i] + (at_lower && !at_upper ? 0.5 : at_upper && !at_lower ? -0.5 : 0.0);
            lv[i] = at_lower ? lp->lv[i] : lp->lv[i] - 1.0;
            uv[i] = at_upper ? lp->uv[i] : lp->uv[i] + 1.0;
            value[b] += c[i] * x;
        }
    }
    batch_lp_problem_t problem = make_batch_problem(lp);
    batch_pdhg_parameters_t params = test_parameters(true);
    params.termination_criteria.eps_optimal_relative = 1e-7;
    params.termination_criteria.eps_feasible_relative = 1e-7;
    params.termination_criteria.iteration_limit = 400000;
    batch_pdhg_solver_state_t *state = batch_initialize_solver_state(&problem, &params);
    batch_optimize(state, &params);
    int cold = batch_get_total_count(state);
    int err = batch_update_objective_vector(state, c, false) + batch_update_variable_bounds(state, lv, uv, false);
    batch_optimize(state, &params);
    int warm = batch_get_total_count(state);

    batch_termination_reason_t *reason = malloc(K * sizeof(*reason));
    batch_residual_t *res = malloc(K * sizeof(*res));
    batch_get_termination_reason(state, reason);
    batch_compute_residual(state, res);
    int optimal = 0;
    double worst = 0.0;
    for (int b = 0; b < K; ++b)
    {
        optimal += reason[b] == BATCH_TERMINATION_REASON_OPTIMAL;
        worst = fmax(worst, fabs(res[b].primal_objective_value - value[b]) / (1.0 + fabs(value[b])));
    }
    char detail[160];
    snprintf(detail,
             sizeof(detail),
             "%d iterations, then %d after the update: %d/%d optimal, objective rel err %.1e",
             cold,
             warm,
             optimal,
             K,
             worst);
    report(per_instance_matrix ? "update to a known optimum, per-inst." : "update to a known optimum",
           err == 0 && optimal == K && worst < 1e-5,
           detail);
    free(c);
    free(lv);
    free(uv);
    free(value);
    free(reason);
    free(res);
    batch_pdhg_solver_state_free(state);
    test_lp_free(lp);
}

// The known optimal pair as the start: batch_get_solution returns it and the first check stops; data
// that are not finite are refused.
static void test_set_start(void)
{
    test_lp_t *lp = generate_test_lp(200, 300, 6, 8, 23, 1.0);
    const int K = lp->batch_size;
    const size_t nK = (size_t)lp->n * K, mK = (size_t)lp->m * K;
    batch_lp_problem_t problem = make_batch_problem(lp);
    batch_pdhg_parameters_t params = test_parameters(true);
    batch_pdhg_solver_state_t *state = batch_initialize_solver_state(&problem, &params);
    int err = batch_set_start(state, lp->x_opt, lp->y_opt);
    double *x = malloc(nK * sizeof(double)), *y = malloc(mK * sizeof(double));
    batch_get_solution(state, x, y);
    double diff = fmax(max_rel_diff(x, lp->x_opt, nK), max_rel_diff(y, lp->y_opt, mK));
    batch_optimize(state, &params);

    batch_termination_reason_t *reason = malloc(K * sizeof(*reason));
    int *count = malloc(K * sizeof(int));
    batch_get_termination_reason(state, reason);
    batch_get_iteration_count(state, count);
    int optimal = 0, most = 0;
    for (int b = 0; b < K; ++b)
    {
        optimal += reason[b] == BATCH_TERMINATION_REASON_OPTIMAL;
        most = count[b] > most ? count[b] : most;
    }

    x[0] = NAN;
    y[0] = INFINITY;
    int refused = (batch_set_start(state, x, NULL) != 0) + (batch_set_start(state, NULL, y) != 0) +
        (batch_update_objective_vector(state, y, false) != 0) +
        (batch_update_variable_bounds(state, x, NULL, false) != 0);
    char detail[160];
    snprintf(detail,
             sizeof(detail),
             "round trip rel diff %.1e, %d/%d optimal within %d iterations, %d/4 bad inputs refused",
             diff,
             optimal,
             K,
             most,
             refused);
    report("start at the optimum",
           err == 0 && diff < 1e-14 && optimal == K && most <= params.termination_evaluation_frequency && refused == 4,
           detail);
    free(x);
    free(y);
    free(reason);
    free(count);
    batch_pdhg_solver_state_free(state);
    test_lp_free(lp);
}

static void run_update_tests(const schedule_t *schedule)
{
    test_updates_equal_setup(schedule, false);
    test_updates_equal_setup(schedule, true);
    test_update_optimality(false);
    test_update_optimality(true);
    test_set_start();
}

static void run_all_tests(void)
{
    test_lp_t *lp = generate_test_lp(120, 180, 6, 10, 1, 1.0);
    batch_lp_problem_t problem = make_batch_problem(lp);
    schedule_t schedule = {3, {400, 400, 400, 0}, {1, 1, 0, 0}, {NULL, NULL, NULL, NULL}};

    test_known_optimum(lp);

    compare_with_cpu("gpu vs cpu reference", lp, &problem, &schedule, 1e-9);

    unsigned char *even = (unsigned char *)malloc(lp->batch_size);
    unsigned char *odd = (unsigned char *)malloc(lp->batch_size);
    for (int b = 0; b < lp->batch_size; ++b)
    {
        even[b] = (b % 2 == 0);
        odd[b] = (b % 2 == 1);
    }
    schedule_t masked = {3, {300, 300, 300, 0}, {1, 1, 0, 0}, {even, odd, NULL, NULL}};
    compare_with_cpu("per-instance restarts", lp, &problem, &masked, 1e-9);

    // shared objective and variable bounds: the first instance's vectors for every instance
    test_lp_t *shared = generate_test_lp(120, 180, 6, 10, 1, 1.0);
    for (int b = 1; b < lp->batch_size; ++b)
    {
        memcpy(shared->c + (size_t)b * lp->n, lp->c, lp->n * sizeof(double));
        memcpy(shared->lv + (size_t)b * lp->n, lp->lv, lp->n * sizeof(double));
        memcpy(shared->uv + (size_t)b * lp->n, lp->uv, lp->n * sizeof(double));
    }
    batch_lp_problem_t shared_problem = make_batch_problem(lp);
    shared_problem.objective_vector_shared = true;
    shared_problem.variable_bounds_shared = true;
    compare_with_cpu("shared c and variable bounds", shared, &shared_problem, &schedule, 1e-9);

    test_graph_vs_direct(lp, &schedule);
    test_given_singular_value(lp, &schedule);
    test_batch_vs_single(lp, &schedule);
    test_solve_to_optimality();
    test_solve_batch_vs_single();
    test_iteration_limit();
    test_optimize_warm_start();
    test_infeasibility_detection();
    test_iterate_in_calls();
    run_per_instance_tests(&schedule);
    run_common_data_tests(&schedule);
    run_update_tests(&schedule);

    free(even);
    free(odd);
    test_lp_free(shared);
    test_lp_free(lp);
}

int main(int argc, char **argv)
{
    if (argc > 1)
        g_device = atoi(argv[1]);
    printf("batchPDHG tests on device %d\n", g_device);
    g_backend = BATCH_SPMM_FUSED;
    run_all_tests();
    g_backend = BATCH_SPMM_CUSPARSE;
    run_all_tests();
    printf("%d failure(s)\n", g_failures);
    return g_failures == 0 ? 0 : 1;
}
