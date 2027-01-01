#include "flash_knn.cuh"
#include "gades3_kendall.cuh"
#include "pc_runtime.cuh"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>
#include <cublas_v2.h>
#include <cuda_runtime.h>
#ifdef _OPENMP
#include <omp.h>
#endif

extern "C" {
void matrix_Euclidean_distance_same_block(double*, double*, double*, int*, int*, int*);
void matrix_Euclidean_distance_different_blocks(double*, double*, double*, int*, int*, int*);
void matrix_Cosine_distance_same_block(double*, double*, double*, int*, int*, int*);
void matrix_Cosine_distance_different_blocks(double*, double*, double*, int*, int*, int*);
void matrix_Pearson_distance_same_block(double*, double*, double*, int*, int*, int*);
void matrix_Pearson_distance_different_blocks(double*, double*, double*, int*, int*, int*);
void matrix_Manhattan_distance_same_block(double*, double*, double*, int*, int*, int*);
void matrix_Manhattan_distance_different_blocks(double*, double*, double*, int*, int*, int*);
void matrix_Spearman_distance_same_block(double*, double*, double*, int*, int*, int*);
void matrix_Spearman_distance_different_blocks(double*, double*, double*, int*, int*, int*);
void matrix_Kendall_distance_same_block(double*, double*, double*, int*, int*, int*);
void matrix_Kendall_distance_different_blocks(double*, double*, double*, int*, int*, int*);

void matrix_Euclidean_sparse_per_cell_pair_distance_same_block(
    int*, int*, double*, int*, int*, double*, double*, int*, int*, int*, int*, int*);
void matrix_Euclidean_sparse_per_cell_pair_distance_different_blocks(
    int*, int*, double*, int*, int*, double*, double*, int*, int*, int*, int*, int*);
void matrix_Cosine_sparse_per_cell_pair_distance_same_block(
    int*, int*, double*, int*, int*, double*, double*, int*, int*, int*, int*, int*);
void matrix_Cosine_sparse_per_cell_pair_distance_different_blocks(
    int*, int*, double*, int*, int*, double*, double*, int*, int*, int*, int*, int*);
void matrix_Pearson_sparse_per_cell_pair_distance_same_block(
    int*, int*, double*, int*, int*, double*, double*, int*, int*, int*, int*, int*);
void matrix_Pearson_sparse_per_cell_pair_distance_different_blocks(
    int*, int*, double*, int*, int*, double*, double*, int*, int*, int*, int*, int*);
void matrix_Manhattan_sparse_per_cell_pair_distance_same_block(
    int*, int*, double*, int*, int*, double*, double*, int*, int*, int*, int*, int*);
void matrix_Manhattan_sparse_per_cell_pair_distance_different_blocks(
    int*, int*, double*, int*, int*, double*, double*, int*, int*, int*, int*, int*);
void matrix_Spearman_sparse_per_cell_pair_distance_same_block(
    int*, int*, double*, int*, int*, double*, double*, int*, int*, int*, int*, int*);
void matrix_Spearman_sparse_per_cell_pair_distance_different_blocks(
    int*, int*, double*, int*, int*, double*, double*, int*, int*, int*, int*, int*);
void matrix_Kendall_sparse_per_cell_pair_distance_same_block(
    int*, int*, double*, int*, int*, double*, double*, int*, int*, int*, int*, int*);
void matrix_Kendall_sparse_per_cell_pair_distance_different_blocks(
    int*, int*, double*, int*, int*, double*, double*, int*, int*, int*, int*, int*);
}

namespace {

typedef void (*gpu_dense_fn)(double*, double*, double*, int*, int*, int*);
typedef void (*gpu_sparse_fn)(int*, int*, double*, int*, int*, double*,
                              double*, int*, int*, int*, int*, int*);

static gpu_dense_fn kGpuDenseSame[6] = {
    matrix_Euclidean_distance_same_block,
    matrix_Cosine_distance_same_block,
    matrix_Pearson_distance_same_block,
    matrix_Manhattan_distance_same_block,
    matrix_Spearman_distance_same_block,
    matrix_Kendall_distance_same_block,
};
static gpu_dense_fn kGpuDenseDiff[6] = {
    matrix_Euclidean_distance_different_blocks,
    matrix_Cosine_distance_different_blocks,
    matrix_Pearson_distance_different_blocks,
    matrix_Manhattan_distance_different_blocks,
    matrix_Spearman_distance_different_blocks,
    matrix_Kendall_distance_different_blocks,
};
static gpu_sparse_fn kGpuSparseSame[6] = {
    matrix_Euclidean_sparse_per_cell_pair_distance_same_block,
    matrix_Cosine_sparse_per_cell_pair_distance_same_block,
    matrix_Pearson_sparse_per_cell_pair_distance_same_block,
    matrix_Manhattan_sparse_per_cell_pair_distance_same_block,
    matrix_Spearman_sparse_per_cell_pair_distance_same_block,
    matrix_Kendall_sparse_per_cell_pair_distance_same_block,
};
static gpu_sparse_fn kGpuSparseDiff[6] = {
    matrix_Euclidean_sparse_per_cell_pair_distance_different_blocks,
    matrix_Cosine_sparse_per_cell_pair_distance_different_blocks,
    matrix_Pearson_sparse_per_cell_pair_distance_different_blocks,
    matrix_Manhattan_sparse_per_cell_pair_distance_different_blocks,
    matrix_Spearman_sparse_per_cell_pair_distance_different_blocks,
    matrix_Kendall_sparse_per_cell_pair_distance_different_blocks,
};

inline int fk_pad16(int x) { return ((x + 15) / 16) * 16; }

__host__ __device__ inline bool fk_better(double d, int32_t idx, double cur_d, int32_t cur_idx) {
    if (isnan(d)) return false;
    if (isnan(cur_d)) return true;
    return (d < cur_d) || (d == cur_d && idx < cur_idx);
}

__global__ void fk_init_topk_kernel(int n_samples, int k, int32_t* top_idx, double* top_dist) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= n_samples) return;
    int64_t off = (int64_t)r * k;
    for (int t = 0; t < k; ++t) {
        top_idx[off + t] = INT32_MAX;
        top_dist[off + t] = INFINITY;
    }
}

__global__ void fk_build_binary_block(
    const int32_t* col_ptr, const int32_t* row_idx,
    int32_t c0, int32_t len, int32_t F_pad, int8_t* B_colmajor)
{
    int lc = blockIdx.x;
    if (lc >= len) return;
    int c = c0 + lc;
    int s = col_ptr[c], e = col_ptr[c + 1];
    int64_t base = (int64_t)lc * F_pad;
    for (int i = s + threadIdx.x; i < e; i += blockDim.x) {
        B_colmajor[base + row_idx[i]] = 1;
    }
}

// GPU-resident fused tile distance + Top-K merge for binary {0,1} data.
// Supports metric in {0=euclidean, 3=manhattan, 5=kendall} directly from B_i^T B_j!
__global__ void fk_merge_binary_gram_kernel(
    const int32_t* gram, int32_t ld_gram,
    const int32_t* nnz_col, int32_t n_genes, int32_t metric,
    int32_t ca0, int32_t la, int32_t cb0, int32_t lb,
    int32_t k, int32_t transpose_view,
    int32_t* top_idx, double* top_dist)
{
    int lr = blockIdx.x * blockDim.x + threadIdx.x;
    int n_rows = transpose_view ? lb : la;
    int n_cols = transpose_view ? la : lb;
    if (lr >= n_rows) return;

    int row_glob = (transpose_view ? cb0 : ca0) + lr;
    int col_base = (transpose_view ? ca0 : cb0);
    int64_t nnz_r = (int64_t)nnz_col[row_glob];
    double inv_pairs = (n_genes >= 2) ? (2.0 / ((double)n_genes * (double)(n_genes - 1))) : 0.0;

    int64_t off = (int64_t)row_glob * k;
    int32_t* r_idx = top_idx + off;
    double* r_dist = top_dist + off;

    // Fast register path for common k <= 32
    if (k <= 32) {
        double bv[32];
        int32_t bi[32];
        int wp = 0;
        for (int t = 0; t < k; ++t) {
            bv[t] = r_dist[t];
            bi[t] = r_idx[t];
            if (t > 0 && fk_better(bv[wp], bi[wp], bv[t], bi[t])) wp = t;
        }
        double wd = bv[wp];
        int32_t wi = bi[wp];

        for (int lc = 0; lc < n_cols; ++lc) {
            int col_glob = col_base + lc;
            if (col_glob == row_glob) continue;
            int64_t m = transpose_view
                ? (int64_t)gram[(int64_t)lr * ld_gram + lc]
                : (int64_t)gram[(int64_t)lc * ld_gram + lr];
            int64_t nnz_c = (int64_t)nnz_col[col_glob];
            double d = 0.0;
            if (metric == 5) {
                d = (double)((nnz_r - m) * (nnz_c - m)) * inv_pairs;
            } else if (metric == 3) {
                d = (double)(nnz_r + nnz_c - 2 * m);
            } else {
                int64_t l1 = nnz_r + nnz_c - 2 * m;
                d = (l1 > 0) ? sqrt((double)l1) : 0.0;
            }
            if (fk_better(d, col_glob, wd, wi)) {
                bv[wp] = d; bi[wp] = col_glob;
                wp = 0;
                for (int t = 1; t < k; ++t) {
                    if (fk_better(bv[wp], bi[wp], bv[t], bi[t])) wp = t;
                }
                wd = bv[wp]; wi = bi[wp];
            }
        }
        for (int t = 0; t < k; ++t) { r_dist[t] = bv[t]; r_idx[t] = bi[t]; }
        return;
    }

    int wp = 0;
    for (int t = 1; t < k; ++t) {
        if (fk_better(r_dist[wp], r_idx[wp], r_dist[t], r_idx[t])) wp = t;
    }
    double wd = r_dist[wp];
    int32_t wi = r_idx[wp];
    for (int lc = 0; lc < n_cols; ++lc) {
        int col_glob = col_base + lc;
        if (col_glob == row_glob) continue;
        int64_t m = transpose_view
            ? (int64_t)gram[(int64_t)lr * ld_gram + lc]
            : (int64_t)gram[(int64_t)lc * ld_gram + lr];
        int64_t nnz_c = (int64_t)nnz_col[col_glob];
        double d = 0.0;
        if (metric == 5) {
            d = (double)((nnz_r - m) * (nnz_c - m)) * inv_pairs;
        } else if (metric == 3) {
            d = (double)(nnz_r + nnz_c - 2 * m);
        } else {
            int64_t l1 = nnz_r + nnz_c - 2 * m;
            d = (l1 > 0) ? sqrt((double)l1) : 0.0;
        }
        if (fk_better(d, col_glob, wd, wi)) {
            r_dist[wp] = d; r_idx[wp] = col_glob;
            wp = 0;
            for (int t = 1; t < k; ++t) {
                if (fk_better(r_dist[wp], r_idx[wp], r_dist[t], r_idx[t])) wp = t;
            }
            wd = r_dist[wp]; wi = r_idx[wp];
        }
    }
}

void sort_topk_rows_gpu_host(int n_samples, int k, int32_t* out_idx, double* out_dist) {
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < n_samples; ++r) {
        size_t off = (size_t)r * (size_t)k;
        std::vector<std::pair<double, int32_t>> pairs(k);
        for (int t = 0; t < k; ++t) pairs[t] = {out_dist[off + t], out_idx[off + t]};
        std::sort(pairs.begin(), pairs.end(),
                  [](const std::pair<double, int32_t>& a, const std::pair<double, int32_t>& b) {
                      return fk_better(a.first, a.second, b.first, b.second);
                  });
        for (int t = 0; t < k; ++t) {
            out_dist[off + t] = pairs[t].first;
            out_idx[off + t] = pairs[t].second;
        }
    }
}

void merge_tile_host_from_gpu(
    const double* tile, int ca0, int la, int cb0, int lb,
    int k, bool transpose_view,
    int32_t* out_idx, double* out_dist)
{
    int n_rows = transpose_view ? lb : la;
    int n_cols = transpose_view ? la : lb;
    int row_base = transpose_view ? cb0 : ca0;
    int col_base = transpose_view ? ca0 : cb0;

    #pragma omp parallel for schedule(static)
    for (int lr = 0; lr < n_rows; ++lr) {
        int r_glob = row_base + lr;
        size_t off = (size_t)r_glob * (size_t)k;
        int32_t* r_idx = out_idx + off;
        double* r_dist = out_dist + off;

        int wp = 0;
        for (int t = 1; t < k; ++t) {
            if (fk_better(r_dist[wp], r_idx[wp], r_dist[t], r_idx[t])) wp = t;
        }
        double wd = r_dist[wp];
        int32_t wi = r_idx[wp];

        for (int lc = 0; lc < n_cols; ++lc) {
            int c_glob = col_base + lc;
            if (c_glob == r_glob) continue;
            double d = transpose_view
                ? tile[(size_t)lr * (size_t)la + (size_t)lc]
                : tile[(size_t)lc * (size_t)la + (size_t)lr];
            if (fk_better(d, c_glob, wd, wi)) {
                r_dist[wp] = d; r_idx[wp] = c_glob;
                wp = 0;
                for (int t = 1; t < k; ++t) {
                    if (fk_better(r_dist[wp], r_idx[wp], r_dist[t], r_idx[t])) wp = t;
                }
                wd = r_dist[wp]; wi = r_idx[wp];
            }
        }
    }
}

void run_binary_flash_knn_gpu(
    const int* row_idx_in, const int* col_ptr_in, const double* data_in,
    int n_genes, int n_samples, int k, int metric, int block_size,
    int32_t* out_indices, double* out_distances)
{
    // Strip explicit zeros and build positive CSC
    std::vector<int32_t> ptr(n_samples + 1, 0), nnz_col(n_samples, 0);
    int total = 0;
    for (int c = 0; c < n_samples; ++c) {
        int cnt = 0;
        for (int p = col_ptr_in[c]; p < col_ptr_in[c + 1]; ++p) {
            if (data_in[p] > 0.0) ++cnt;
        }
        nnz_col[c] = cnt;
        total += cnt;
        ptr[c + 1] = total;
    }
    std::vector<int32_t> rows(total);
    for (int c = 0; c < n_samples; ++c) {
        int dst = ptr[c];
        for (int p = col_ptr_in[c]; p < col_ptr_in[c + 1]; ++p) {
            if (data_in[p] > 0.0) rows[dst++] = row_idx_in[p];
        }
    }

    int F_pad = fk_pad16(n_genes);
    int max_b = (F_pad > 0) ? (int)((1024ULL * 1024 * 1024) / (2ULL * F_pad)) : 4096;
    int B = (block_size > 0) ? fk_pad16(std::min(block_size, n_samples))
                             : std::min(4096, std::max(64, (max_b / 16) * 16));
    B = std::min(B, fk_pad16(n_samples));
    if (B < 16) B = 16;

    int32_t *d_ptr = nullptr, *d_rows = nullptr, *d_nnz = nullptr;
    int32_t *d_gram = nullptr, *d_top_idx = nullptr;
    double *d_top_dist = nullptr;
    int8_t *d_Ba = nullptr, *d_Bb = nullptr;

    gpuMallocChk(&d_ptr, (size_t)(n_samples + 1) * sizeof(int32_t));
    gpuMallocChk(&d_rows, std::max<size_t>(1, rows.size()) * sizeof(int32_t));
    gpuMallocChk(&d_nnz, (size_t)n_samples * sizeof(int32_t));
    gpuMallocChk(&d_Ba, std::max<size_t>(16, (size_t)F_pad * B));
    gpuMallocChk(&d_Bb, std::max<size_t>(16, (size_t)F_pad * B));
    gpuMallocChk(&d_gram, (size_t)B * B * sizeof(int32_t));
    gpuMallocChk(&d_top_idx, (size_t)n_samples * k * sizeof(int32_t));
    gpuMallocChk(&d_top_dist, (size_t)n_samples * k * sizeof(double));

    cudaMemcpy(d_ptr, ptr.data(), (size_t)(n_samples + 1) * sizeof(int32_t), cudaMemcpyHostToDevice);
    if (!rows.empty())
        cudaMemcpy(d_rows, rows.data(), rows.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_nnz, nnz_col.data(), (size_t)n_samples * sizeof(int32_t), cudaMemcpyHostToDevice);

    fk_init_topk_kernel<<<(n_samples + 255) / 256, 256>>>(n_samples, k, d_top_idx, d_top_dist);

    cublasHandle_t handle = pc_cublas_handle();
    int32_t alpha = 1, beta = 0;
    int nb = (n_samples + B - 1) / B;

    for (int bi = 0; bi < nb; ++bi) {
        int ca0 = bi * B, la = std::min(B, n_samples - ca0);
        int la_pad = fk_pad16(la);
        cudaMemset(d_Ba, 0, (size_t)F_pad * la_pad);
        fk_build_binary_block<<<la, 256>>>(d_ptr, d_rows, ca0, la, F_pad, d_Ba);

        for (int bj = bi; bj < nb; ++bj) {
            int cb0 = bj * B, lb = std::min(B, n_samples - cb0);
            int lb_pad = fk_pad16(lb);
            const int8_t* ptr_B = d_Ba;
            if (bj != bi) {
                cudaMemset(d_Bb, 0, (size_t)F_pad * lb_pad);
                fk_build_binary_block<<<lb, 256>>>(d_ptr, d_rows, cb0, lb, F_pad, d_Bb);
                ptr_B = d_Bb;
            }
            cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N,
                         la_pad, lb_pad, F_pad,
                         &alpha, d_Ba, CUDA_R_8I, F_pad,
                         ptr_B, CUDA_R_8I, F_pad,
                         &beta, d_gram, CUDA_R_32I, la_pad,
                         CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

            fk_merge_binary_gram_kernel<<<(la + 255) / 256, 256>>>(
                d_gram, la_pad, d_nnz, n_genes, metric,
                ca0, la, cb0, lb, k, 0, d_top_idx, d_top_dist);
            if (bj != bi) {
                fk_merge_binary_gram_kernel<<<(lb + 255) / 256, 256>>>(
                    d_gram, la_pad, d_nnz, n_genes, metric,
                    ca0, la, cb0, lb, k, 1, d_top_idx, d_top_dist);
            }
            gpuErrchk(cudaPeekAtLastError());
        }
    }

    cudaMemcpy(out_indices, d_top_idx, (size_t)n_samples * k * sizeof(int32_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(out_distances, d_top_dist, (size_t)n_samples * k * sizeof(double), cudaMemcpyDeviceToHost);
    sort_topk_rows_gpu_host(n_samples, k, out_indices, out_distances);

    cudaFree(d_top_dist); cudaFree(d_top_idx); cudaFree(d_gram);
    cudaFree(d_Ba); cudaFree(d_Bb);
    cudaFree(d_ptr); cudaFree(d_rows); cudaFree(d_nnz);
}

struct GpuCscSlice {
    std::vector<int> indptr;
    std::vector<int> indices;
    std::vector<double> data;
    int nnz = 0;
};

GpuCscSlice slice_csc_cols_gpu(const int* indptr, const int* indices, const double* data,
                               int c0, int len) {
    GpuCscSlice s;
    s.indptr.resize(len + 1);
    int base = indptr[c0], end = indptr[c0 + len];
    s.nnz = end - base;
    for (int j = 0; j <= len; ++j) s.indptr[j] = indptr[c0 + j] - base;
    if (s.nnz > 0) {
        s.indices.assign(indices + base, indices + end);
        s.data.assign(data + base, data + end);
    } else {
        s.indices.resize(1, 0);
        s.data.resize(1, 0.0);
    }
    return s;
}

} // namespace

extern "C" {

int gades_flash_knn_dense_gpu(
    const double* X, int n_features, int n_samples,
    int k, int metric, int block_size,
    int32_t* out_indices, double* out_distances)
{
    if (metric < 0 || metric > 5) return -1;
    if (n_features < 1 || n_samples < 2 || k < 1 || k >= n_samples) return -2;

    int B = (block_size > 0) ? std::min(block_size, n_samples) : std::min(2048, n_samples);
    const double inf = std::numeric_limits<double>::infinity();
    std::fill(out_indices, out_indices + (size_t)n_samples * k, INT32_MAX);
    std::fill(out_distances, out_distances + (size_t)n_samples * k, inf);

    std::vector<double> tile((size_t)B * (size_t)B);
    int nb = (n_samples + B - 1) / B;
    int N = n_features;

    for (int bi = 0; bi < nb; ++bi) {
        int ca0 = bi * B, la = std::min(B, n_samples - ca0);
        double* ptr_a = const_cast<double*>(X + (size_t)ca0 * (size_t)n_features);
        for (int bj = bi; bj < nb; ++bj) {
            int cb0 = bj * B, lb = std::min(B, n_samples - cb0);
            if (bi == bj) {
                int LA = la;
                kGpuDenseSame[metric](ptr_a, ptr_a, tile.data(), &N, &LA, &LA);
                merge_tile_host_from_gpu(tile.data(), ca0, la, cb0, lb, k, false, out_indices, out_distances);
            } else {
                double* ptr_b = const_cast<double*>(X + (size_t)cb0 * (size_t)n_features);
                int LA = la, LB = lb;
                kGpuDenseDiff[metric](ptr_a, ptr_b, tile.data(), &N, &LA, &LB);
                merge_tile_host_from_gpu(tile.data(), ca0, la, cb0, lb, k, false, out_indices, out_distances);
                merge_tile_host_from_gpu(tile.data(), ca0, la, cb0, lb, k, true, out_indices, out_distances);
            }
        }
    }

    sort_topk_rows_gpu_host(n_samples, k, out_indices, out_distances);
    return 0;
}

int gades_flash_knn_sparse_gpu(
    const int* indices, const int* indptr, const double* data,
    int n_features, int n_samples, int nnz,
    int k, int metric, int block_size,
    int32_t* out_indices, double* out_distances)
{
    if (metric < 0 || metric > 5) return -1;
    if (n_features < 1 || n_samples < 2 || k < 1 || k >= n_samples) return -2;

    PcCscView v = pc_csc_canonical(indptr, indices, data, n_samples, nnz, "gades_flash_knn_sparse_gpu");

    // Fast GPU-resident zero-copy path for binary {0,1} sparse matrices on
    // Euclidean (0), Manhattan (3), Kendall (5): handles 80k+ cells in seconds!
    if (metric == 0 || metric == 3 || metric == 5) {
        const char* dis = std::getenv("GADES_DISABLE_GADES3");
        bool g3_on = !(dis && dis[0] && dis[0] != '0');
        if (g3_on) {
            Gades3KendallProfile prof = gades3_profile_csc_values(v.values, nnz);
            if (prof.all_nonneg && prof.chosen_tier == 0) {
                run_binary_flash_knn_gpu(v.row_idx, indptr, v.values,
                                         n_features, n_samples, k, metric, block_size,
                                         out_indices, out_distances);
                return 0;
            }
        }
    }

    int B = (block_size > 0) ? std::min(block_size, n_samples) : std::min(2048, n_samples);
    const double inf = std::numeric_limits<double>::infinity();
    std::fill(out_indices, out_indices + (size_t)n_samples * k, INT32_MAX);
    std::fill(out_distances, out_distances + (size_t)n_samples * k, inf);

    std::vector<double> tile((size_t)B * (size_t)B);
    int nb = (n_samples + B - 1) / B;
    int N = n_features;

    for (int bi = 0; bi < nb; ++bi) {
        int ca0 = bi * B, la = std::min(B, n_samples - ca0);
        GpuCscSlice sa = slice_csc_cols_gpu(indptr, v.row_idx, v.values, ca0, la);
        int LA = la, NNZA = sa.nnz;
        for (int bj = bi; bj < nb; ++bj) {
            int cb0 = bj * B, lb = std::min(B, n_samples - cb0);
            if (bi == bj) {
                kGpuSparseSame[metric](sa.indices.data(), sa.indptr.data(), sa.data.data(),
                                       sa.indices.data(), sa.indptr.data(), sa.data.data(),
                                       tile.data(), &N, &LA, &LA, &NNZA, &NNZA);
                merge_tile_host_from_gpu(tile.data(), ca0, la, cb0, lb, k, false, out_indices, out_distances);
            } else {
                GpuCscSlice sb = slice_csc_cols_gpu(indptr, v.row_idx, v.values, cb0, lb);
                int LB = lb, NNZB = sb.nnz;
                kGpuSparseDiff[metric](sa.indices.data(), sa.indptr.data(), sa.data.data(),
                                       sb.indices.data(), sb.indptr.data(), sb.data.data(),
                                       tile.data(), &N, &LA, &LB, &NNZA, &NNZB);
                merge_tile_host_from_gpu(tile.data(), ca0, la, cb0, lb, k, false, out_indices, out_distances);
                merge_tile_host_from_gpu(tile.data(), ca0, la, cb0, lb, k, true, out_indices, out_distances);
            }
        }
    }

    sort_topk_rows_gpu_host(n_samples, k, out_indices, out_distances);
    return 0;
}

} // extern "C"
