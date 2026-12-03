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

// Modified from cuPDLPx src/spmv_backend.cu: products with A and A^T on the columns of the batch
// layout.

#include "utils.h"

static const double HOST_ONE = 1.0;
static const double HOST_ZERO = 0.0;

typedef enum
{
    SPMM_KERNEL = 0,
    SPMM_CUSPARSE_SPMV,
    SPMM_CUSPARSE_SPMM
} spmm_implementation_t;

typedef struct
{
    cusparseSpMatDescr_t mat;
    cusparseDnVecDescr_t vec_x;
    cusparseDnVecDescr_t vec_y;
    cusparseDnMatDescr_t mat_x;
    cusparseDnMatDescr_t mat_y;
    void *buffer;
} cusparse_product_t;

typedef struct
{
    spmm_implementation_t implementation;
    int num_columns;
    bool absolute;
    cudaStream_t stream;
    const cu_sparse_matrix_csr_t *A;
    const cu_sparse_matrix_csr_t *AT;
    cusparseSpMMAlg_t algorithm;
    cusparse_product_t ax;
    cusparse_product_t atx;
} batch_spmm_ctx_t;

// y = M x, one thread per entry; column j uses the matrix of instance j % value_columns
__global__ void csr_spmm_kernel(const int *__restrict__ row_ptr,
                                const int *__restrict__ col_ind,
                                const double *__restrict__ val,
                                const int *__restrict__ value_map,
                                int value_columns,
                                bool absolute,
                                const double *__restrict__ x,
                                double *__restrict__ y,
                                int num_rows,
                                int num_columns)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= num_rows * num_columns)
        return;
    int row = i / num_columns;
    int column = i - row * num_columns;
    int b = column % value_columns;
    if (absolute)
    {
        const int v = batch_column(value_columns, b);
        double sum = 0.0;
        for (int p = row_ptr[row]; p < row_ptr[row + 1]; ++p)
            sum += fabs(batch_matrix_value(val, value_map, value_columns, p, v)) * x[col_ind[p] * num_columns + column];
        y[i] = sum;
    }
    else
    {
        y[i] = batch_csr_row_dot(row_ptr, col_ind, val, value_map, value_columns, x, row, column, num_columns, b);
    }
}

static cusparseSpMMAlg_t cusparse_algorithm(int algorithm)
{
    switch (algorithm)
    {
        case 1:
            return CUSPARSE_SPMM_CSR_ALG1;
        case 2:
            return CUSPARSE_SPMM_CSR_ALG2;
        default:
            return CUSPARSE_SPMM_ALG_DEFAULT;
    }
}

static void cusparse_product_prepare(cusparseHandle_t sparse_handle,
                                     batch_spmm_ctx_t *ctx,
                                     const cu_sparse_matrix_csr_t *M,
                                     const double *x_init,
                                     double *y_init,
                                     cusparse_product_t *product)
{
    CUSPARSE_CHECK(cusparseCreateCsr(&product->mat,
                                     M->num_rows,
                                     M->num_cols,
                                     M->num_nonzeros,
                                     M->row_ptr,
                                     M->col_ind,
                                     M->val,
                                     CUSPARSE_INDEX_32I,
                                     CUSPARSE_INDEX_32I,
                                     CUSPARSE_INDEX_BASE_ZERO,
                                     CUDA_R_64F));
    size_t buffer_size = 0;
    if (ctx->implementation == SPMM_CUSPARSE_SPMV)
    {
        CUSPARSE_CHECK(cusparseCreateDnVec(&product->vec_x, M->num_cols, (void *)x_init, CUDA_R_64F));
        CUSPARSE_CHECK(cusparseCreateDnVec(&product->vec_y, M->num_rows, y_init, CUDA_R_64F));
        CUSPARSE_CHECK(cusparseSpMV_bufferSize(sparse_handle,
                                               CUSPARSE_OPERATION_NON_TRANSPOSE,
                                               &HOST_ONE,
                                               product->mat,
                                               product->vec_x,
                                               &HOST_ZERO,
                                               product->vec_y,
                                               CUDA_R_64F,
                                               CUSPARSE_SPMV_CSR_ALG2,
                                               &buffer_size));
        CUDA_CHECK(cudaMalloc(&product->buffer, buffer_size > 0 ? buffer_size : 16));
        CUSPARSE_CHECK(cusparseSpMV_preprocess(sparse_handle,
                                               CUSPARSE_OPERATION_NON_TRANSPOSE,
                                               &HOST_ONE,
                                               product->mat,
                                               product->vec_x,
                                               &HOST_ZERO,
                                               product->vec_y,
                                               CUDA_R_64F,
                                               CUSPARSE_SPMV_CSR_ALG2,
                                               product->buffer));
        return;
    }
    CUSPARSE_CHECK(cusparseCreateDnMat(&product->mat_x,
                                       M->num_cols,
                                       ctx->num_columns,
                                       ctx->num_columns,
                                       (void *)x_init,
                                       CUDA_R_64F,
                                       CUSPARSE_ORDER_ROW));
    CUSPARSE_CHECK(cusparseCreateDnMat(
        &product->mat_y, M->num_rows, ctx->num_columns, ctx->num_columns, y_init, CUDA_R_64F, CUSPARSE_ORDER_ROW));
    CUSPARSE_CHECK(cusparseSpMM_bufferSize(sparse_handle,
                                           CUSPARSE_OPERATION_NON_TRANSPOSE,
                                           CUSPARSE_OPERATION_NON_TRANSPOSE,
                                           &HOST_ONE,
                                           product->mat,
                                           product->mat_x,
                                           &HOST_ZERO,
                                           product->mat_y,
                                           CUDA_R_64F,
                                           ctx->algorithm,
                                           &buffer_size));
    CUDA_CHECK(cudaMalloc(&product->buffer, buffer_size > 0 ? buffer_size : 16));
    if (ctx->algorithm == CUSPARSE_SPMM_CSR_ALG1)
    {
        CUSPARSE_CHECK(cusparseSpMM_preprocess(sparse_handle,
                                               CUSPARSE_OPERATION_NON_TRANSPOSE,
                                               CUSPARSE_OPERATION_NON_TRANSPOSE,
                                               &HOST_ONE,
                                               product->mat,
                                               product->mat_x,
                                               &HOST_ZERO,
                                               product->mat_y,
                                               CUDA_R_64F,
                                               ctx->algorithm,
                                               product->buffer));
    }
}

static void cusparse_product_destroy(cusparse_product_t *product)
{
    if (product->buffer)
        CUDA_CHECK(cudaFree(product->buffer));
    if (product->vec_x)
        CUSPARSE_CHECK(cusparseDestroyDnVec(product->vec_x));
    if (product->vec_y)
        CUSPARSE_CHECK(cusparseDestroyDnVec(product->vec_y));
    if (product->mat_x)
        CUSPARSE_CHECK(cusparseDestroyDnMat(product->mat_x));
    if (product->mat_y)
        CUSPARSE_CHECK(cusparseDestroyDnMat(product->mat_y));
    if (product->mat)
        CUSPARSE_CHECK(cusparseDestroySpMat(product->mat));
}

void *batch_spmm_ctx_create(cusparseHandle_t sparse_handle,
                            cudaStream_t stream,
                            const cu_sparse_matrix_csr_t *A,
                            const cu_sparse_matrix_csr_t *AT,
                            int num_columns,
                            batch_spmm_backend_t backend,
                            int cusparse_algorithm_id,
                            bool absolute,
                            const double *ax_x_init,
                            double *ax_y_init,
                            const double *atx_x_init,
                            double *atx_y_init)
{
    batch_spmm_ctx_t *ctx = (batch_spmm_ctx_t *)safe_calloc(1, sizeof(batch_spmm_ctx_t));
    ctx->num_columns = num_columns;
    ctx->absolute = absolute;
    ctx->stream = stream;
    ctx->A = A;
    ctx->AT = AT;
    if (backend == BATCH_SPMM_FUSED || A->value_columns > 1)
        ctx->implementation = SPMM_KERNEL;
    else
        ctx->implementation = num_columns == 1 ? SPMM_CUSPARSE_SPMV : SPMM_CUSPARSE_SPMM;
    if (ctx->implementation == SPMM_KERNEL)
    {
        return (void *)ctx;
    }
    ctx->algorithm = cusparse_algorithm(cusparse_algorithm_id);
    cusparse_product_prepare(sparse_handle, ctx, A, ax_x_init, ax_y_init, &ctx->ax);
    cusparse_product_prepare(sparse_handle, ctx, AT, atx_x_init, atx_y_init, &ctx->atx);
    return (void *)ctx;
}

void batch_spmm_ctx_destroy(void *ctx_void)
{
    batch_spmm_ctx_t *ctx = (batch_spmm_ctx_t *)ctx_void;
    if (ctx == NULL)
    {
        return;
    }
    cusparse_product_destroy(&ctx->ax);
    cusparse_product_destroy(&ctx->atx);
    free(ctx);
}

static void spmm_execute(cusparseHandle_t sparse_handle,
                         batch_spmm_ctx_t *ctx,
                         const cu_sparse_matrix_csr_t *M,
                         cusparse_product_t *product,
                         const double *x,
                         double *y)
{
    switch (ctx->implementation)
    {
        case SPMM_CUSPARSE_SPMV:
            CUSPARSE_CHECK(cusparseDnVecSetValues(product->vec_x, (void *)x));
            CUSPARSE_CHECK(cusparseDnVecSetValues(product->vec_y, y));
            CUSPARSE_CHECK(cusparseSpMV(sparse_handle,
                                        CUSPARSE_OPERATION_NON_TRANSPOSE,
                                        &HOST_ONE,
                                        product->mat,
                                        product->vec_x,
                                        &HOST_ZERO,
                                        product->vec_y,
                                        CUDA_R_64F,
                                        CUSPARSE_SPMV_CSR_ALG2,
                                        product->buffer));
            break;
        case SPMM_CUSPARSE_SPMM:
            CUSPARSE_CHECK(cusparseDnMatSetValues(product->mat_x, (void *)x));
            CUSPARSE_CHECK(cusparseDnMatSetValues(product->mat_y, y));
            CUSPARSE_CHECK(cusparseSpMM(sparse_handle,
                                        CUSPARSE_OPERATION_NON_TRANSPOSE,
                                        CUSPARSE_OPERATION_NON_TRANSPOSE,
                                        &HOST_ONE,
                                        product->mat,
                                        product->mat_x,
                                        &HOST_ZERO,
                                        product->mat_y,
                                        CUDA_R_64F,
                                        ctx->algorithm,
                                        product->buffer));
            break;
        case SPMM_KERNEL:
            csr_spmm_kernel<<<batch_num_blocks((long long)M->num_rows * ctx->num_columns),
                              THREADS_PER_BLOCK,
                              0,
                              ctx->stream>>>(M->row_ptr,
                                             M->col_ind,
                                             M->val,
                                             M->value_map,
                                             M->value_columns,
                                             ctx->absolute,
                                             x,
                                             y,
                                             M->num_rows,
                                             ctx->num_columns);
            break;
    }
}

void batch_spmm_Ax(cusparseHandle_t sparse_handle, void *ctx_void, const double *x, double *y)
{
    batch_spmm_ctx_t *ctx = (batch_spmm_ctx_t *)ctx_void;
    spmm_execute(sparse_handle, ctx, ctx->A, &ctx->ax, x, y);
}

void batch_spmm_ATx(cusparseHandle_t sparse_handle, void *ctx_void, const double *x, double *y)
{
    batch_spmm_ctx_t *ctx = (batch_spmm_ctx_t *)ctx_void;
    spmm_execute(sparse_handle, ctx, ctx->AT, &ctx->atx, x, y);
}
