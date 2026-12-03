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

// Throughput of batch_run_pdhg_iterations as the batch grows.
// Usage: bench_batch_pdhg [--m M] [--n N] [--row-nnz R] [--K 1,8,64] [--iters I] [--windows W]
//                         [--backend fused|cusparse] [--alg 0..2] [--no-graph] [--device D] [--seed S]
//                         [--per-instance SPREAD]
// --per-instance gives every instance its own matrix values (generate_test_lp_per_instance).

#define _POSIX_C_SOURCE 200809L

#include "batch_pdhg.h"
#include "lp_generator.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_seconds(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + 1e-9 * ts.tv_nsec;
}

static int compare_double(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

int main(int argc, char **argv)
{
    int m = 20000, n = 30000, row_nnz = 8, iters = 400, windows = 5, alg = 0, device = 0;
    bool graph = true, verbose = false;
    batch_spmm_backend_t backend = BATCH_SPMM_FUSED;
    unsigned long long seed = 11;
    double per_instance = -1.0; // value spread of per-instance matrices; < 0: shared
    int batch_sizes[32] = {1, 4, 16, 64, 256};
    int num_batch_sizes = 5;

    for (int a = 1; a < argc; ++a)
    {
        const char *arg = argv[a];
        const char *value = a + 1 < argc ? argv[a + 1] : "";
        if (strcmp(arg, "--no-graph") == 0)
        {
            graph = false;
            continue;
        }
        if (strcmp(arg, "--verbose") == 0)
        {
            verbose = true;
            continue;
        }
        ++a;
        if (strcmp(arg, "--m") == 0)
            m = atoi(value);
        else if (strcmp(arg, "--n") == 0)
            n = atoi(value);
        else if (strcmp(arg, "--row-nnz") == 0)
            row_nnz = atoi(value);
        else if (strcmp(arg, "--iters") == 0)
            iters = atoi(value);
        else if (strcmp(arg, "--windows") == 0)
            windows = atoi(value);
        else if (strcmp(arg, "--alg") == 0)
            alg = atoi(value);
        else if (strcmp(arg, "--device") == 0)
            device = atoi(value);
        else if (strcmp(arg, "--seed") == 0)
            seed = strtoull(value, NULL, 10);
        else if (strcmp(arg, "--per-instance") == 0)
            per_instance = atof(value);
        else if (strcmp(arg, "--backend") == 0)
        {
            if (strcmp(value, "fused") == 0)
                backend = BATCH_SPMM_FUSED;
            else if (strcmp(value, "cusparse") == 0)
                backend = BATCH_SPMM_CUSPARSE;
            else
            {
                fprintf(stderr, "unknown backend %s (fused|cusparse)\n", value);
                return 2;
            }
        }
        else if (strcmp(arg, "--K") == 0)
        {
            char *list = strdup(value);
            num_batch_sizes = 0;
            for (char *tok = strtok(list, ","); tok && num_batch_sizes < 32; tok = strtok(NULL, ","))
                batch_sizes[num_batch_sizes++] = atoi(tok);
            free(list);
        }
        else
        {
            fprintf(stderr, "unknown argument %s\n", arg);
            return 2;
        }
    }

    printf("bench: m=%d n=%d nnz/row=%d iters/window=%d windows=%d backend=%s alg=%d graph=%s matrix=%s\n",
           m,
           n,
           row_nnz,
           iters,
           windows,
           backend == BATCH_SPMM_FUSED ? "fused" : "cusparse",
           alg,
           graph ? "on" : "off",
           per_instance >= 0.0 ? "per instance" : "shared");
    printf("%6s %9s %11s %11s %14s %10s %9s %12s\n",
           "K",
           "setup s",
           "setup(sv) s",
           "ms/iter",
           "inst-iter/s",
           "vs K=1",
           "kkt ms",
           "median gap");

    double per_iter_single = 0.0;
    for (int t = 0; t < num_batch_sizes; ++t)
    {
        int K = batch_sizes[t];
        test_lp_t *lp = per_instance >= 0.0 ? generate_test_lp_per_instance(m, n, row_nnz, K, seed, 1.0, per_instance)
                                            : generate_test_lp(m, n, row_nnz, K, seed, 1.0);
        batch_lp_problem_t problem = make_batch_problem(lp);
        batch_pdhg_parameters_t params;
        batch_set_default_parameters(&params);
        params.device = device;
        params.spmm_backend = backend;
        params.cusparse_spmm_algorithm = alg;
        params.use_cuda_graph = graph;
        params.verbose = verbose;

        double setup_start = now_seconds();
        batch_pdhg_solver_state_t *state = batch_initialize_solver_state(&problem, &params);
        if (!state)
            return 1;
        double setup_seconds = now_seconds() - setup_start;

        batch_run_pdhg_iterations(state, iters); // warm-up, includes the graph capture
        batch_perform_restart(state, NULL);
        batch_synchronize(state);
        double start = now_seconds();
        for (int w = 0; w < windows; ++w)
            batch_run_pdhg_iterations(state, iters);
        batch_synchronize(state);
        double per_iter = (now_seconds() - start) / ((double)windows * iters);

        // KKT check of the whole batch: two products and two batched reductions
        batch_residual_t *res = (batch_residual_t *)malloc(K * sizeof(batch_residual_t));
        double *gaps = (double *)malloc(K * sizeof(double));
        batch_compute_residual(state, res);
        double kkt_start = now_seconds();
        for (int r = 0; r < 5; ++r)
            batch_compute_residual(state, res);
        double kkt_ms = (now_seconds() - kkt_start) / 5.0 * 1e3;
        for (int b = 0; b < K; ++b)
            gaps[b] = res[b].relative_objective_gap;
        qsort(gaps, K, sizeof(double), compare_double);

        // the same setup with the max singular value of this state: no power iteration
        params.max_singular_value = batch_get_max_singular_value(state);
        batch_pdhg_solver_state_free(state);
        double setup_sv_start = now_seconds();
        batch_pdhg_solver_state_t *state_sv = batch_initialize_solver_state(&problem, &params);
        double setup_sv_seconds = now_seconds() - setup_sv_start;
        batch_pdhg_solver_state_free(state_sv);

        if (K == 1)
            per_iter_single = per_iter;
        char speedup[32] = "-";
        if (per_iter_single > 0.0)
            snprintf(speedup, sizeof(speedup), "%.1fx", per_iter_single * K / per_iter);
        printf("%6d %9.2f %11.2f %11.4f %14.3e %10s %9.3f %12.2e\n",
               K,
               setup_seconds,
               setup_sv_seconds,
               per_iter * 1e3,
               K / per_iter,
               speedup,
               kkt_ms,
               gaps[K / 2]);
        fflush(stdout);
        free(res);
        free(gaps);
        test_lp_free(lp);
    }
    return 0;
}
