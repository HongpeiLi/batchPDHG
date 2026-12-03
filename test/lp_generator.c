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

#include "lp_generator.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#define TEST_PI 3.14159265358979323846

typedef struct
{
    uint64_t state;
} test_rng_t;

// splitmix64
static uint64_t rng_next(test_rng_t *rng)
{
    uint64_t z = (rng->state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static double rng_uniform(test_rng_t *rng)
{
    return (double)(rng_next(rng) >> 11) * (1.0 / 9007199254740992.0);
}

static double rng_range(test_rng_t *rng, double a, double b)
{
    return a + (b - a) * rng_uniform(rng);
}

static double rng_normal(test_rng_t *rng)
{
    double u1 = rng_uniform(rng);
    double u2 = rng_uniform(rng);
    if (u1 < 1e-300)
        u1 = 1e-300;
    return sqrt(-2.0 * log(u1)) * cos(2.0 * TEST_PI * u2);
}

static int compare_int(const void *a, const void *b)
{
    int x = *(const int *)a, y = *(const int *)b;
    return (x > y) - (x < y);
}

static void *checked_malloc(size_t bytes)
{
    void *p = malloc(bytes > 0 ? bytes : 1);
    if (!p)
        abort();
    return p;
}

// value_spread < 0: a shared matrix
static test_lp_t *generate(int m, int n, int row_nnz, int batch_size, uint64_t seed, double spread, double value_spread)
{
    test_rng_t rng = {seed};
    test_lp_t *lp = (test_lp_t *)calloc(1, sizeof(test_lp_t));
    const int per_row = row_nnz < n ? row_nnz : n;
    lp->m = m;
    lp->n = n;
    lp->batch_size = batch_size;
    lp->nnz = m * per_row;

    double *row_scale = (double *)checked_malloc(m * sizeof(double));
    double *col_scale = (double *)checked_malloc(n * sizeof(double));
    for (int i = 0; i < m; ++i)
        row_scale[i] = pow(10.0, rng_range(&rng, -spread, spread));
    for (int j = 0; j < n; ++j)
        col_scale[j] = pow(10.0, rng_range(&rng, -spread, spread));

    lp->row_ptr = (int *)checked_malloc((m + 1) * sizeof(int));
    lp->col_ind = (int *)checked_malloc(lp->nnz * sizeof(int));
    lp->values = (double *)checked_malloc(lp->nnz * sizeof(double));
    char *used = (char *)calloc(n, 1);
    int *cols = (int *)checked_malloc(per_row * sizeof(int));
    lp->row_ptr[0] = 0;
    for (int i = 0; i < m; ++i)
    {
        int count = 0;
        while (count < per_row)
        {
            int j = (int)(rng_next(&rng) % (uint64_t)n);
            if (!used[j])
            {
                used[j] = 1;
                cols[count++] = j;
            }
        }
        qsort(cols, per_row, sizeof(int), compare_int);
        for (int t = 0; t < per_row; ++t)
        {
            int j = cols[t];
            used[j] = 0;
            double a = rng_normal(&rng);
            if (fabs(a) < 0.05)
                a = a < 0 ? -0.05 : 0.05;
            lp->col_ind[i * per_row + t] = j;
            lp->values[i * per_row + t] = a * row_scale[i] * col_scale[j];
        }
        lp->row_ptr[i + 1] = (i + 1) * per_row;
    }
    free(used);
    free(cols);
    free(row_scale);
    free(col_scale);
    if (value_spread >= 0.0)
    {
        // per-instance values from a stream of their own
        test_rng_t value_rng = {seed ^ 0x5DEECE66DULL};
        double *shared_values = lp->values;
        lp->values = (double *)checked_malloc((size_t)batch_size * lp->nnz * sizeof(double));
        for (int b = 0; b < batch_size; ++b)
            for (int p = 0; p < lp->nnz; ++p)
                lp->values[(size_t)b * lp->nnz + p] =
                    shared_values[p] * pow(10.0, rng_range(&value_rng, -value_spread, value_spread));
        free(shared_values);
        lp->values_per_instance = true;
    }

    const size_t nK = (size_t)n * batch_size, mK = (size_t)m * batch_size;
    lp->c = (double *)checked_malloc(nK * sizeof(double));
    lp->lv = (double *)checked_malloc(nK * sizeof(double));
    lp->uv = (double *)checked_malloc(nK * sizeof(double));
    lp->x_opt = (double *)checked_malloc(nK * sizeof(double));
    lp->lc = (double *)checked_malloc(mK * sizeof(double));
    lp->uc = (double *)checked_malloc(mK * sizeof(double));
    lp->y_opt = (double *)checked_malloc(mK * sizeof(double));
    lp->opt_value = (double *)checked_malloc(batch_size * sizeof(double));

    double *reduced_cost = (double *)checked_malloc(n * sizeof(double));
    double *ax = (double *)checked_malloc(m * sizeof(double));
    for (int b = 0; b < batch_size; ++b)
    {
        double *c = lp->c + (size_t)b * n, *lv = lp->lv + (size_t)b * n, *uv = lp->uv + (size_t)b * n;
        double *x = lp->x_opt + (size_t)b * n;
        double *lc = lp->lc + (size_t)b * m, *uc = lp->uc + (size_t)b * m, *y = lp->y_opt + (size_t)b * m;
        const double *values = lp->values + (lp->values_per_instance ? (size_t)b * lp->nnz : 0);

        // variables: the status fixes the sign of the reduced cost
        for (int j = 0; j < n; ++j)
        {
            double t = rng_uniform(&rng);
            if (t < 0.6) // box
            {
                lv[j] = rng_range(&rng, -2.0, 1.0);
                uv[j] = lv[j] + rng_range(&rng, 0.5, 5.0);
                double s = rng_uniform(&rng);
                if (s < 0.35)
                {
                    x[j] = lv[j];
                    reduced_cost[j] = rng_range(&rng, 0.1, 2.0);
                }
                else if (s < 0.7)
                {
                    x[j] = uv[j];
                    reduced_cost[j] = -rng_range(&rng, 0.1, 2.0);
                }
                else
                {
                    x[j] = rng_range(&rng, lv[j], uv[j]);
                    reduced_cost[j] = 0.0;
                }
            }
            else if (t < 0.75) // lower bound only
            {
                lv[j] = rng_range(&rng, -2.0, 2.0);
                uv[j] = INFINITY;
                if (rng_uniform(&rng) < 0.5)
                {
                    x[j] = lv[j];
                    reduced_cost[j] = rng_range(&rng, 0.1, 2.0);
                }
                else
                {
                    x[j] = lv[j] + rng_range(&rng, 0.5, 3.0);
                    reduced_cost[j] = 0.0;
                }
            }
            else if (t < 0.9) // upper bound only
            {
                lv[j] = -INFINITY;
                uv[j] = rng_range(&rng, -2.0, 2.0);
                if (rng_uniform(&rng) < 0.5)
                {
                    x[j] = uv[j];
                    reduced_cost[j] = -rng_range(&rng, 0.1, 2.0);
                }
                else
                {
                    x[j] = uv[j] - rng_range(&rng, 0.5, 3.0);
                    reduced_cost[j] = 0.0;
                }
            }
            else // free
            {
                lv[j] = -INFINITY;
                uv[j] = INFINITY;
                x[j] = rng_range(&rng, -3.0, 3.0);
                reduced_cost[j] = 0.0;
            }
        }

        for (int i = 0; i < m; ++i)
        {
            double sum = 0.0;
            for (int p = lp->row_ptr[i]; p < lp->row_ptr[i + 1]; ++p)
                sum += values[p] * x[lp->col_ind[p]];
            ax[i] = sum;
        }

        // constraints: y > 0 pairs with an active lower bound, y < 0 with an active upper bound
        for (int i = 0; i < m; ++i)
        {
            double t = rng_uniform(&rng);
            double a = ax[i];
            if (t < 0.3) // equality
            {
                lc[i] = uc[i] = a;
                y[i] = rng_normal(&rng);
            }
            else if (t < 0.55) // >=
            {
                uc[i] = INFINITY;
                if (rng_uniform(&rng) < 0.5)
                {
                    lc[i] = a;
                    y[i] = rng_range(&rng, 0.1, 2.0);
                }
                else
                {
                    lc[i] = a - rng_range(&rng, 0.5, 3.0);
                    y[i] = 0.0;
                }
            }
            else if (t < 0.8) // <=
            {
                lc[i] = -INFINITY;
                if (rng_uniform(&rng) < 0.5)
                {
                    uc[i] = a;
                    y[i] = -rng_range(&rng, 0.1, 2.0);
                }
                else
                {
                    uc[i] = a + rng_range(&rng, 0.5, 3.0);
                    y[i] = 0.0;
                }
            }
            else // range
            {
                double s = rng_uniform(&rng);
                if (s < 0.35)
                {
                    lc[i] = a;
                    uc[i] = a + rng_range(&rng, 0.5, 3.0);
                    y[i] = rng_range(&rng, 0.1, 2.0);
                }
                else if (s < 0.7)
                {
                    uc[i] = a;
                    lc[i] = a - rng_range(&rng, 0.5, 3.0);
                    y[i] = -rng_range(&rng, 0.1, 2.0);
                }
                else
                {
                    lc[i] = a - rng_range(&rng, 0.5, 3.0);
                    uc[i] = a + rng_range(&rng, 0.5, 3.0);
                    y[i] = 0.0;
                }
            }
        }

        // c = A^T y + reduced cost: (x, y) satisfies the KKT conditions
        for (int j = 0; j < n; ++j)
            c[j] = reduced_cost[j];
        for (int i = 0; i < m; ++i)
            for (int p = lp->row_ptr[i]; p < lp->row_ptr[i + 1]; ++p)
                c[lp->col_ind[p]] += values[p] * y[i];
        double obj = 0.0;
        for (int j = 0; j < n; ++j)
            obj += c[j] * x[j];
        lp->opt_value[b] = obj;
    }
    free(reduced_cost);
    free(ax);
    return lp;
}

test_lp_t *generate_test_lp(int m, int n, int row_nnz, int batch_size, uint64_t seed, double spread)
{
    return generate(m, n, row_nnz, batch_size, seed, spread, -1.0);
}

test_lp_t *generate_test_lp_per_instance(
    int m, int n, int row_nnz, int batch_size, uint64_t seed, double spread, double value_spread)
{
    return generate(m, n, row_nnz, batch_size, seed, spread, value_spread);
}

static double *copy_slice(const double *src, int len, int b)
{
    double *dst = (double *)checked_malloc(len * sizeof(double));
    memcpy(dst, src + (size_t)b * len, len * sizeof(double));
    return dst;
}

test_lp_t *extract_test_instance(const test_lp_t *lp, int b)
{
    test_lp_t *one = (test_lp_t *)calloc(1, sizeof(test_lp_t));
    one->m = lp->m;
    one->n = lp->n;
    one->batch_size = 1;
    one->nnz = lp->nnz;
    one->row_ptr = (int *)checked_malloc((lp->m + 1) * sizeof(int));
    one->col_ind = (int *)checked_malloc(lp->nnz * sizeof(int));
    one->values = (double *)checked_malloc(lp->nnz * sizeof(double));
    memcpy(one->row_ptr, lp->row_ptr, (lp->m + 1) * sizeof(int));
    memcpy(one->col_ind, lp->col_ind, lp->nnz * sizeof(int));
    memcpy(one->values, lp->values + (lp->values_per_instance ? (size_t)b * lp->nnz : 0), lp->nnz * sizeof(double));
    one->c = copy_slice(lp->c, lp->n, b);
    one->lv = copy_slice(lp->lv, lp->n, b);
    one->uv = copy_slice(lp->uv, lp->n, b);
    one->lc = copy_slice(lp->lc, lp->m, b);
    one->uc = copy_slice(lp->uc, lp->m, b);
    one->x_opt = copy_slice(lp->x_opt, lp->n, b);
    one->y_opt = copy_slice(lp->y_opt, lp->m, b);
    one->opt_value = copy_slice(lp->opt_value, 1, b);
    return one;
}

void test_lp_free(test_lp_t *lp)
{
    if (!lp)
        return;
    free(lp->row_ptr);
    free(lp->col_ind);
    free(lp->values);
    free(lp->c);
    free(lp->lv);
    free(lp->uv);
    free(lp->lc);
    free(lp->uc);
    free(lp->x_opt);
    free(lp->y_opt);
    free(lp->opt_value);
    free(lp);
}

batch_lp_problem_t make_batch_problem(const test_lp_t *lp)
{
    batch_lp_problem_t prob;
    memset(&prob, 0, sizeof(prob));
    prob.num_variables = lp->n;
    prob.num_constraints = lp->m;
    prob.batch_size = lp->batch_size;
    prob.constraint_matrix_num_nonzeros = lp->nnz;
    prob.constraint_matrix_row_pointers = lp->row_ptr;
    prob.constraint_matrix_col_indices = lp->col_ind;
    prob.constraint_matrix_values = lp->values;
    prob.constraint_matrix_per_instance = lp->values_per_instance;
    prob.objective_vector = lp->c;
    prob.variable_lower_bound = lp->lv;
    prob.variable_upper_bound = lp->uv;
    prob.constraint_lower_bound = lp->lc;
    prob.constraint_upper_bound = lp->uc;
    return prob;
}
