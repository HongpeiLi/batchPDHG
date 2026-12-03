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

// Random batches of LPs with known optimal solutions.

#pragma once

#include "batch_pdhg.h"

#include <stdint.h>

typedef struct
{
    int m, n, batch_size, nnz;
    int *row_ptr;
    int *col_ind;
    double *values; // nnz, or batch_size * nnz (instance-major) with values_per_instance
    bool values_per_instance;
    // per-instance data, instance-major: entry j of instance b at [b * len + j]
    double *c, *lv, *uv, *lc, *uc;
    // an optimal primal-dual pair of every instance and its optimal value
    double *x_opt, *y_opt, *opt_value;
} test_lp_t;

// A has row_nnz nonzeros per row with magnitudes in 10^(-2 spread) .. 10^(2 spread); the data of
// every instance come from a random primal-dual pair that satisfies the KKT conditions.
test_lp_t *generate_test_lp(int m, int n, int row_nnz, int batch_size, uint64_t seed, double spread);

// The same with per-instance matrix values: the shared value times 10^u, u uniform in
// [-value_spread, value_spread] per nonzero and instance.
test_lp_t *generate_test_lp_per_instance(
    int m, int n, int row_nnz, int batch_size, uint64_t seed, double spread, double value_spread);

// instance b of lp as a batch of one, with a shared matrix (its own values)
test_lp_t *extract_test_instance(const test_lp_t *lp, int b);

void test_lp_free(test_lp_t *lp);

// a batch_lp_problem_t that points into lp
batch_lp_problem_t make_batch_problem(const test_lp_t *lp);
