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

#include "cpu_reference.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

struct cpu_reference
{
    int m, n, batch_size, nnz;
    double reflection_coefficient;
    double *tau, *sigma;                // per instance
    int *row_ptr, *col_ind;             // CSR of A
    int *t_row_ptr, *t_col_ind, *t_map; // A^T: the entries of a column in row order, t_map -> CSR position
    double *val;                        // scaled values, CSR order
    double *e, *d;                      // cumulative row and column scaling
    double *cs, *os;                    // bound-objective scales, per instance
    double *c, *lv, *uv, *lc, *uc;      // scaled data, instance-major
    double *x, *x0, *xp, *xr, *y, *y0, *yp;
    int *count;
};

static double *alloc_doubles(size_t count)
{
    double *p = (double *)malloc((count > 0 ? count : 1) * sizeof(double));
    if (!p)
        abort();
    return p;
}

static double *copy_doubles(const double *src, size_t count)
{
    double *p = alloc_doubles(count);
    memcpy(p, src, count * sizeof(double));
    return p;
}

static double pow_fast(double v, double p)
{
    if (p == 2.0)
        return v * v;
    if (p == 1.0)
        return v;
    if (p == 0.5)
        return sqrt(v);
    return pow(v, p);
}

static double clamp_sqrt(double v)
{
    return v < 1e-12 ? 1.0 : sqrt(v);
}

// one step of the diagonal scaling: the matrix only, as batchPDHG's scale_problem
static void scale_problem(
    cpu_reference_t *r, const double *con_scale, const double *var_scale, const double *inv_con, const double *inv_var)
{
    (void)con_scale;
    (void)var_scale;
    for (int i = 0; i < r->m; ++i)
        for (int p = r->row_ptr[i]; p < r->row_ptr[i + 1]; ++p)
            r->val[p] *= inv_var[r->col_ind[p]] * inv_con[i];
}

// the cumulative diagonal scaling applied to the vectors once (batchPDHG scale_vectors)
static void scale_vectors(cpu_reference_t *r)
{
    for (int b = 0; b < r->batch_size; ++b)
    {
        for (int j = 0; j < r->n; ++j)
        {
            size_t t = (size_t)b * r->n + j;
            double inv_dj = 1.0 / r->d[j];
            r->c[t] *= inv_dj;
            r->lv[t] *= r->d[j];
            r->uv[t] *= r->d[j];
            r->x0[t] *= r->d[j];
        }
        for (int i = 0; i < r->m; ++i)
        {
            size_t t = (size_t)b * r->m + i;
            double inv_ei = 1.0 / r->e[i];
            r->lc[t] *= inv_ei;
            r->uc[t] *= inv_ei;
            r->y0[t] *= r->e[i];
        }
    }
}

cpu_reference_t *cpu_reference_create(const test_lp_t *lp, const batch_pdhg_parameters_t *params, double step_size)
{
    cpu_reference_t *r = (cpu_reference_t *)calloc(1, sizeof(cpu_reference_t));
    const int m = lp->m, n = lp->n, K = lp->batch_size, nnz = lp->nnz;
    r->m = m;
    r->n = n;
    r->batch_size = K;
    r->nnz = nnz;
    r->reflection_coefficient = params->reflection_coefficient;

    r->row_ptr = (int *)malloc((m + 1) * sizeof(int));
    r->col_ind = (int *)malloc(nnz * sizeof(int));
    memcpy(r->row_ptr, lp->row_ptr, (m + 1) * sizeof(int));
    memcpy(r->col_ind, lp->col_ind, nnz * sizeof(int));
    r->val = copy_doubles(lp->values, nnz);

    r->t_row_ptr = (int *)calloc(n + 1, sizeof(int));
    r->t_col_ind = (int *)malloc(nnz * sizeof(int));
    r->t_map = (int *)malloc(nnz * sizeof(int));
    for (int p = 0; p < nnz; ++p)
        r->t_row_ptr[r->col_ind[p] + 1]++;
    for (int j = 0; j < n; ++j)
        r->t_row_ptr[j + 1] += r->t_row_ptr[j];
    int *next = (int *)malloc(n * sizeof(int));
    memcpy(next, r->t_row_ptr, n * sizeof(int));
    for (int i = 0; i < m; ++i)
        for (int p = r->row_ptr[i]; p < r->row_ptr[i + 1]; ++p)
        {
            int pos = next[r->col_ind[p]]++;
            r->t_col_ind[pos] = i;
            r->t_map[pos] = p;
        }
    free(next);

    const size_t nK = (size_t)n * K, mK = (size_t)m * K;
    r->c = copy_doubles(lp->c, nK);
    r->lv = copy_doubles(lp->lv, nK);
    r->uv = copy_doubles(lp->uv, nK);
    r->lc = copy_doubles(lp->lc, mK);
    r->uc = copy_doubles(lp->uc, mK);
    r->x0 = alloc_doubles(nK);
    r->y0 = alloc_doubles(mK);
    memset(r->x0, 0, nK * sizeof(double));
    memset(r->y0, 0, mK * sizeof(double));

    r->e = alloc_doubles(m);
    r->d = alloc_doubles(n);
    for (int i = 0; i < m; ++i)
        r->e[i] = 1.0;
    for (int j = 0; j < n; ++j)
        r->d[j] = 1.0;
    double *con_scale = alloc_doubles(m), *inv_con = alloc_doubles(m);
    double *var_scale = alloc_doubles(n), *inv_var = alloc_doubles(n);

    // geometric mean
    if (params->geometric_mean_iterations > 0)
    {
        for (int i = 0; i < m; ++i)
            inv_con[i] = 1.0;
        for (int j = 0; j < n; ++j)
            inv_var[j] = 1.0;
        for (int it = 0; it < params->geometric_mean_iterations; ++it)
        {
            for (int i = 0; i < m; ++i)
            {
                double lo = INFINITY, hi = 0.0;
                for (int p = r->row_ptr[i]; p < r->row_ptr[i + 1]; ++p)
                {
                    double s = fabs(r->val[p]) * inv_var[r->col_ind[p]];
                    if (!(s > 0.0 && isfinite(s)))
                        continue;
                    lo = fmin(lo, s);
                    hi = fmax(hi, s);
                }
                if (hi > 0.0)
                    inv_con[i] = fmin(fmax(1.0 / (sqrt(lo) * sqrt(hi)), 1.0 / 1e20), 1e20);
            }
            for (int j = 0; j < n; ++j)
            {
                double lo = INFINITY, hi = 0.0;
                for (int pos = r->t_row_ptr[j]; pos < r->t_row_ptr[j + 1]; ++pos)
                {
                    double s = fabs(r->val[r->t_map[pos]]) * inv_con[r->t_col_ind[pos]];
                    if (!(s > 0.0 && isfinite(s)))
                        continue;
                    lo = fmin(lo, s);
                    hi = fmax(hi, s);
                }
                if (hi > 0.0)
                    inv_var[j] = fmin(fmax(1.0 / (sqrt(lo) * sqrt(hi)), 1.0 / 1e20), 1e20);
            }
        }
        for (int i = 0; i < m; ++i)
        {
            con_scale[i] = 1.0 / inv_con[i];
            r->e[i] *= con_scale[i];
        }
        for (int j = 0; j < n; ++j)
        {
            var_scale[j] = 1.0 / inv_var[j];
            r->d[j] *= var_scale[j];
        }
        scale_problem(r, con_scale, var_scale, inv_con, inv_var);
    }

    // Ruiz and Pock-Chambolle: one row pass and one column pass, then scale_problem
    for (int pass = 0; pass < params->l_inf_ruiz_iterations + (params->has_pock_chambolle_alpha ? 1 : 0); ++pass)
    {
        bool ruiz = pass < params->l_inf_ruiz_iterations;
        double alpha = params->pock_chambolle_alpha;
        for (int i = 0; i < m; ++i)
        {
            double acc = 0.0;
            for (int p = r->row_ptr[i]; p < r->row_ptr[i + 1]; ++p)
            {
                double v = fabs(r->val[p]);
                if (!isfinite(v))
                    v = 0.0;
                if (ruiz)
                    acc = v > acc ? v : acc;
                else
                    acc += pow_fast(v, alpha);
            }
            con_scale[i] = clamp_sqrt(acc);
            r->e[i] *= con_scale[i];
            inv_con[i] = 1.0 / con_scale[i];
        }
        for (int j = 0; j < n; ++j)
        {
            double acc = 0.0;
            for (int pos = r->t_row_ptr[j]; pos < r->t_row_ptr[j + 1]; ++pos)
            {
                double v = fabs(r->val[r->t_map[pos]]);
                if (!isfinite(v))
                    v = 0.0;
                if (ruiz)
                    acc = v > acc ? v : acc;
                else
                    acc += pow_fast(v, 2.0 - alpha);
            }
            var_scale[j] = clamp_sqrt(acc);
            r->d[j] *= var_scale[j];
            inv_var[j] = 1.0 / var_scale[j];
        }
        scale_problem(r, con_scale, var_scale, inv_con, inv_var);
    }
    free(con_scale);
    free(inv_con);
    free(var_scale);
    free(inv_var);
    scale_vectors(r);

    // bound-objective rescaling, per instance
    r->cs = alloc_doubles(K);
    r->os = alloc_doubles(K);
    r->tau = alloc_doubles(K);
    r->sigma = alloc_doubles(K);
    for (int b = 0; b < K; ++b)
    {
        double *c = r->c + (size_t)b * n, *lv = r->lv + (size_t)b * n, *uv = r->uv + (size_t)b * n;
        double *x0 = r->x0 + (size_t)b * n;
        double *lc = r->lc + (size_t)b * m, *uc = r->uc + (size_t)b * m, *y0 = r->y0 + (size_t)b * m;
        r->cs[b] = 1.0;
        r->os[b] = 1.0;
        if (params->bound_objective_rescaling)
        {
            double bnd = 0.0, obj = 0.0;
            for (int i = 0; i < m; ++i)
            {
                bool fL = isfinite(lc[i]), fU = isfinite(uc[i]);
                if (fL && (!fU || fabs(lc[i] - uc[i]) > 1e-12))
                    bnd += lc[i] * lc[i];
                if (fU)
                    bnd += uc[i] * uc[i];
            }
            for (int j = 0; j < n; ++j)
                obj += c[j] * c[j];
            r->cs[b] = 1.0 / (sqrt(bnd) + 1.0);
            r->os[b] = 1.0 / (sqrt(obj) + 1.0);
            for (int i = 0; i < m; ++i)
            {
                lc[i] *= r->cs[b];
                uc[i] *= r->cs[b];
                y0[i] *= r->os[b];
            }
            for (int j = 0; j < n; ++j)
            {
                lv[j] *= r->cs[b];
                uv[j] *= r->cs[b];
                c[j] *= r->os[b];
                x0[j] *= r->cs[b];
            }
        }
        double weight = 1.0;
        if (!params->bound_objective_rescaling)
        {
            double bsq = 0.0, osq = 0.0;
            for (int i = 0; i < m; ++i)
            {
                double L = lp->lc[(size_t)b * m + i], U = lp->uc[(size_t)b * m + i];
                if (isfinite(L) && L != U)
                    bsq += L * L;
                if (isfinite(U))
                    bsq += U * U;
            }
            for (int j = 0; j < n; ++j)
                osq += lp->c[(size_t)b * n + j] * lp->c[(size_t)b * n + j];
            weight = (sqrt(osq) + 1.0) / (sqrt(bsq) + 1.0);
        }
        r->tau[b] = step_size / weight;
        r->sigma[b] = step_size * weight;
    }

    r->x = copy_doubles(r->x0, nK);
    r->xp = copy_doubles(r->x0, nK);
    r->xr = alloc_doubles(nK);
    memset(r->xr, 0, nK * sizeof(double));
    r->y = copy_doubles(r->y0, mK);
    r->yp = copy_doubles(r->y0, mK);
    r->count = (int *)calloc(K, sizeof(int));
    return r;
}

void cpu_reference_run(cpu_reference_t *r, int num_iterations)
{
    const int m = r->m, n = r->n;
    const double rho = r->reflection_coefficient;
    double *aty = alloc_doubles(n), *ax = alloc_doubles(m);
    for (int b = 0; b < r->batch_size; ++b)
    {
        double *x = r->x + (size_t)b * n, *x0 = r->x0 + (size_t)b * n, *xp = r->xp + (size_t)b * n;
        double *xr = r->xr + (size_t)b * n;
        double *y = r->y + (size_t)b * m, *y0 = r->y0 + (size_t)b * m, *yp = r->yp + (size_t)b * m;
        const double *c = r->c + (size_t)b * n, *lv = r->lv + (size_t)b * n, *uv = r->uv + (size_t)b * n;
        const double *lc = r->lc + (size_t)b * m, *uc = r->uc + (size_t)b * m;
        const double tau = r->tau[b], sigma = r->sigma[b];
        for (int it = 1; it <= num_iterations; ++it)
        {
            bool major = (it == 1 || it == num_iterations);
            int current_k = r->count[b] + it;
            double weight = (double)current_k / (double)(current_k + 1);
            for (int j = 0; j < n; ++j)
            {
                double sum = 0.0;
                for (int pos = r->t_row_ptr[j]; pos < r->t_row_ptr[j + 1]; ++pos)
                    sum += r->val[r->t_map[pos]] * y[r->t_col_ind[pos]];
                aty[j] = sum;
            }
            for (int j = 0; j < n; ++j)
            {
                double temp = x[j] - tau * (c[j] - aty[j]);
                double temp_proj = fmax(lv[j], fmin(temp, uv[j]));
                if (major)
                    xp[j] = temp_proj;
                xr[j] = 2.0 * temp_proj - x[j];
                double reflected = rho * xr[j] + (1.0 - rho) * x[j];
                x[j] = weight * reflected + (1.0 - weight) * x0[j];
            }
            for (int i = 0; i < m; ++i)
            {
                double sum = 0.0;
                for (int p = r->row_ptr[i]; p < r->row_ptr[i + 1]; ++p)
                    sum += r->val[p] * xr[r->col_ind[p]];
                ax[i] = sum;
            }
            for (int i = 0; i < m; ++i)
            {
                double temp = y[i] / sigma - ax[i];
                double temp_proj = fmax(-uc[i], fmin(temp, -lc[i]));
                double reflected;
                if (major)
                {
                    yp[i] = (temp - temp_proj) * sigma;
                    reflected = rho * (2.0 * yp[i] - y[i]) + (1.0 - rho) * y[i];
                }
                else
                {
                    reflected = rho * (2.0 * (temp - temp_proj) * sigma - y[i]) + (1.0 - rho) * y[i];
                }
                y[i] = weight * reflected + (1.0 - weight) * y0[i];
            }
        }
        r->count[b] += num_iterations;
    }
    free(aty);
    free(ax);
}

void cpu_reference_restart(cpu_reference_t *r, const unsigned char *mask)
{
    for (int b = 0; b < r->batch_size; ++b)
    {
        if (mask && !mask[b])
            continue;
        for (int j = 0; j < r->n; ++j)
        {
            size_t t = (size_t)b * r->n + j;
            r->x[t] = r->x0[t] = r->xp[t];
        }
        for (int i = 0; i < r->m; ++i)
        {
            size_t t = (size_t)b * r->m + i;
            r->y[t] = r->y0[t] = r->yp[t];
        }
        r->count[b] = 0;
    }
}

void cpu_reference_solution(const cpu_reference_t *r, double *primal, double *dual)
{
    for (int b = 0; b < r->batch_size; ++b)
    {
        for (int j = 0; j < r->n; ++j)
            primal[(size_t)b * r->n + j] = r->xp[(size_t)b * r->n + j] / r->d[j] / r->cs[b];
        for (int i = 0; i < r->m; ++i)
            dual[(size_t)b * r->m + i] = r->yp[(size_t)b * r->m + i] / r->e[i] / r->os[b];
    }
}

void cpu_reference_free(cpu_reference_t *r)
{
    if (!r)
        return;
    free(r->tau);
    free(r->sigma);
    free(r->row_ptr);
    free(r->col_ind);
    free(r->t_row_ptr);
    free(r->t_col_ind);
    free(r->t_map);
    free(r->val);
    free(r->e);
    free(r->d);
    free(r->cs);
    free(r->os);
    free(r->c);
    free(r->lv);
    free(r->uv);
    free(r->lc);
    free(r->uc);
    free(r->x);
    free(r->x0);
    free(r->xp);
    free(r->xr);
    free(r->y);
    free(r->y0);
    free(r->yp);
    free(r->count);
    free(r);
}
