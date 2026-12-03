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

// Helpers shared by the test programs.

#pragma once

#include "batch_pdhg.h"
#include "lp_generator.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_device = 0;
static int g_failures = 0;
static batch_spmm_backend_t g_backend = BATCH_SPMM_FUSED;

static inline void report(const char *name, bool ok, const char *detail)
{
    printf("[%s] %-8s %-32s %s\n",
           ok ? "PASS" : "FAIL",
           g_backend == BATCH_SPMM_FUSED ? "fused" : "cusparse",
           name,
           detail);
    fflush(stdout);
    if (!ok)
        ++g_failures;
}

static inline double max_rel_diff(const double *a, const double *b, size_t count)
{
    double worst = 0.0;
    for (size_t i = 0; i < count; ++i)
    {
        double d = fabs(a[i] - b[i]) / fmax(1.0, fabs(b[i]));
        if (isnan(d))
            return INFINITY;
        if (d > worst)
            worst = d;
    }
    return worst;
}

static inline batch_pdhg_parameters_t test_parameters(bool use_cuda_graph)
{
    batch_pdhg_parameters_t params;
    batch_set_default_parameters(&params);
    params.device = g_device;
    params.spmm_backend = g_backend;
    params.use_cuda_graph = use_cuda_graph;
    return params;
}

// Identical termination, iteration counts and solutions of two states.
static inline bool
same_solve(batch_pdhg_solver_state_t *a, batch_pdhg_solver_state_t *b, const test_lp_t *lp, double *diff)
{
    const int K = lp->batch_size;
    size_t nK = (size_t)lp->n * K, mK = (size_t)lp->m * K;
    batch_termination_reason_t *ra = malloc(K * sizeof(*ra)), *rb = malloc(K * sizeof(*rb));
    int *ia = malloc(K * sizeof(int)), *ib = malloc(K * sizeof(int));
    double *xa = malloc(nK * sizeof(double)), *ya = malloc(mK * sizeof(double));
    double *xb = malloc(nK * sizeof(double)), *yb = malloc(mK * sizeof(double));
    batch_get_termination_reason(a, ra);
    batch_get_termination_reason(b, rb);
    batch_get_iteration_count(a, ia);
    batch_get_iteration_count(b, ib);
    batch_get_solution(a, xa, ya);
    batch_get_solution(b, xb, yb);
    bool same = memcmp(ra, rb, K * sizeof(*ra)) == 0 && memcmp(ia, ib, K * sizeof(int)) == 0;
    *diff = fmax(max_rel_diff(xa, xb, nK), max_rel_diff(ya, yb, mK));
    free(ra);
    free(rb);
    free(ia);
    free(ib);
    free(xa);
    free(ya);
    free(xb);
    free(yb);
    return same;
}
