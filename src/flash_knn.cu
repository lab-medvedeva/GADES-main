#include "flash_knn.cuh"
#include "flash_knn_host.h"
#include "gades3_common.cuh"
#include "gades3_kendall.cuh"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <vector>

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

__device__ inline bool fk_dev_better(double d, int32_t idx, double cur_d, int32_t cur_idx) {
    if (isnan(d)) return false;
    if (isnan(cur_d)) return true;
    return (d < cur_d) || (d == cur_d && idx < cur_idx);
}

__device__ inline double fk_binary_metric(int64_t nnz_r, int64_t nnz_c, int64_t m,
                                          int32_t metric, double inv_pairs) {
    if (metric == 5) return (double)((nnz_r - m) * (nnz_c - m)) * inv_pairs;
    int64_t l1 = nnz_r + nnz_c - 2 * m;
    if (metric == 3) return (double)l1;
    return (l1 > 0) ? sqrt((double)l1) : 0.0;
}

__global__ void fk_init_topk_kernel(int n_samples, int k, int32_t* top_idx, double* top_dist) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= n_samples) return;
    int64_t off = (int64_t)r * k;
    for (int t = 0; t < k; ++t) { top_idx[off + t] = INT32_MAX; top_dist[off + t] = INFINITY; }
}

__global__ void fk_build_binary_block(
    const int32_t* col_ptr, const int32_t* row_idx,
    int32_t c0, int32_t len, int32_t F_pad, int8_t* B_colmajor)
{
    int lc = blockIdx.x;
    if (lc >= len) return;
    int c = c0 + lc;
    int64_t base = (int64_t)lc * F_pad;
    for (int i = col_ptr[c] + threadIdx.x; i < col_ptr[c + 1]; i += blockDim.x) {
        B_colmajor[base + row_idx[i]] = 1;
    }
}

__device__ inline void fk_update_row_topk(
    int32_t* r_idx, double* r_dist, int k, int& wp, double& wd, int32_t& wi,
    double d, int32_t col_glob)
{
    if (!fk_dev_better(d, col_glob, wd, wi)) return;
    r_dist[wp] = d;
    r_idx[wp] = col_glob;
    wp = 0;
    for (int t = 1; t < k; ++t) {
        if (fk_dev_better(r_dist[wp], r_idx[wp], r_dist[t], r_idx[t])) wp = t;
    }
    wd = r_dist[wp];
    wi = r_idx[wp];
}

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
    int col_base = transpose_view ? ca0 : cb0;
    int64_t nnz_r = (int64_t)nnz_col[row_glob];
    double inv_pairs = (n_genes >= 2) ? (2.0 / ((double)n_genes * (double)(n_genes - 1))) : 0.0;
    int64_t off = (int64_t)row_glob * k;

    double reg_d[32];
    int32_t reg_i[32];
    double* r_dist = (k <= 32) ? reg_d : (top_dist + off);
    int32_t* r_idx = (k <= 32) ? reg_i : (top_idx + off);
    if (k <= 32) {
        for (int t = 0; t < k; ++t) { reg_d[t] = top_dist[off + t]; reg_i[t] = top_idx[off + t]; }
    }

    int wp = 0;
    for (int t = 1; t < k; ++t) {
        if (fk_dev_better(r_dist[wp], r_idx[wp], r_dist[t], r_idx[t])) wp = t;
    }
    double wd = r_dist[wp];
    int32_t wi = r_idx[wp];

    for (int lc = 0; lc < n_cols; ++lc) {
        int col_glob = col_base + lc;
        if (col_glob == row_glob) continue;
        int64_t m = transpose_view
            ? (int64_t)gram[(int64_t)lr * ld_gram + lc]
            : (int64_t)gram[(int64_t)lc * ld_gram + lr];
        double d = fk_binary_metric(nnz_r, (int64_t)nnz_col[col_glob], m, metric, inv_pairs);
        fk_update_row_topk(r_idx, r_dist, k, wp, wd, wi, d, col_glob);
    }

    if (k <= 32) {
        for (int t = 0; t < k; ++t) { top_dist[off + t] = reg_d[t]; top_idx[off + t] = reg_i[t]; }
    }
}

// GPU-resident zero-copy FlashGADES for binary {0,1} sparse data (Euclidean/Manhattan/Kendall).
// Returns false if duplicate summation yields values > 1 or cuBLAS INT8 fails -> general fallback.
bool try_binary_flash_knn_gpu(
    const int* row_idx_in, const int* col_ptr_in, const double* data_in,
    int n_genes, int n_samples, int k, int metric, int block_size,
    int32_t* out_indices, double* out_distances)
{
    G3CanonCSC csc = g3_canonicalize_csc(row_idx_in, col_ptr_in, data_in, n_genes, n_samples, true);
    if (csc.had_duplicates) {
        Gades3KendallProfile p = gades3_profile_csc_values(csc.vals.data(), (int)csc.vals.size());
        if (!p.all_nonneg || p.chosen_tier != 0) return false;
    }

    int F_pad = g3_pad16(n_genes);
    int max_b = (F_pad > 0) ? (int)((1024ULL * 1024 * 1024) / (2ULL * F_pad)) : 4096;
    int B = (block_size > 0) ? g3_pad16(std::min(block_size, n_samples))
                             : std::min(4096, std::max(64, (max_b / 16) * 16));
    B = std::max(16, std::min(B, g3_pad16(n_samples)));

    G3DeviceBuf<int32_t> d_ptr, d_rows, d_nnz, d_gram, d_top_idx;
    G3DeviceBuf<double> d_top_dist;
    G3DeviceBuf<int8_t> d_Ba, d_Bb;
    d_ptr.upload(csc.col_ptr);
    d_rows.upload(csc.row_idx);
    d_nnz.upload(csc.nnz_col);
    d_Ba.alloc(std::max<size_t>(16, (size_t)F_pad * B));
    d_Bb.alloc(std::max<size_t>(16, (size_t)F_pad * B));
    d_gram.alloc((size_t)B * B);
    d_top_idx.alloc((size_t)n_samples * k);
    d_top_dist.alloc((size_t)n_samples * k);

    fk_init_topk_kernel<<<(n_samples + 255) / 256, 256>>>(n_samples, k, d_top_idx.data(), d_top_dist.data());

    cublasHandle_t handle = pc_cublas_handle();
    int nb = (n_samples + B - 1) / B;
    for (int bi = 0; bi < nb; ++bi) {
        int ca0 = bi * B, la = std::min(B, n_samples - ca0);
        int la_pad = g3_pad16(la);
        d_Ba.zero((size_t)F_pad * la_pad);
        fk_build_binary_block<<<la, 256>>>(d_ptr.data(), d_rows.data(), ca0, la, F_pad, d_Ba.data());

        for (int bj = bi; bj < nb; ++bj) {
            int cb0 = bj * B, lb = std::min(B, n_samples - cb0);
            int lb_pad = g3_pad16(lb);
            const int8_t* ptr_B = d_Ba.data();
            if (bj != bi) {
                d_Bb.zero((size_t)F_pad * lb_pad);
                fk_build_binary_block<<<lb, 256>>>(d_ptr.data(), d_rows.data(), cb0, lb, F_pad, d_Bb.data());
                ptr_B = d_Bb.data();
            }
            if (!g3_gemm_i8(handle, la_pad, lb_pad, F_pad, d_Ba.data(), ptr_B, d_gram.data(), 0))
                return false;

            fk_merge_binary_gram_kernel<<<(la + 255) / 256, 256>>>(
                d_gram.data(), la_pad, d_nnz.data(), n_genes, metric,
                ca0, la, cb0, lb, k, 0, d_top_idx.data(), d_top_dist.data());
            if (bj != bi) {
                fk_merge_binary_gram_kernel<<<(lb + 255) / 256, 256>>>(
                    d_gram.data(), la_pad, d_nnz.data(), n_genes, metric,
                    ca0, la, cb0, lb, k, 1, d_top_idx.data(), d_top_dist.data());
            }
            gpuErrchk(cudaPeekAtLastError());
        }
    }

    d_top_idx.download(out_indices, (size_t)n_samples * k);
    d_top_dist.download(out_distances, (size_t)n_samples * k);
    flash_knn_sort_rows_host(n_samples, k, out_indices, out_distances);
    return true;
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
    flash_knn_init_host(n_samples, k, out_indices, out_distances);

    std::vector<double> tile((size_t)B * (size_t)B);
    int nb = (n_samples + B - 1) / B;
    int N = n_features;

    for (int bi = 0; bi < nb; ++bi) {
        int ca0 = bi * B, la = std::min(B, n_samples - ca0);
        double* ptr_a = const_cast<double*>(X + (size_t)ca0 * (size_t)n_features);
        for (int bj = bi; bj < nb; ++bj) {
            int cb0 = bj * B, lb = std::min(B, n_samples - cb0);
            int LA = la, LB = lb;
            if (bi == bj) {
                kGpuDenseSame[metric](ptr_a, ptr_a, tile.data(), &N, &LA, &LA);
                flash_knn_merge_tile_host(tile.data(), ca0, la, cb0, lb, k, false, out_indices, out_distances);
            } else {
                double* ptr_b = const_cast<double*>(X + (size_t)cb0 * (size_t)n_features);
                kGpuDenseDiff[metric](ptr_a, ptr_b, tile.data(), &N, &LA, &LB);
                flash_knn_merge_tile_host(tile.data(), ca0, la, cb0, lb, k, false, out_indices, out_distances);
                flash_knn_merge_tile_host(tile.data(), ca0, la, cb0, lb, k, true, out_indices, out_distances);
            }
        }
    }

    flash_knn_sort_rows_host(n_samples, k, out_indices, out_distances);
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

    if ((metric == 0 || metric == 3 || metric == 5) && !g3_disabled()) {
        Gades3KendallProfile prof = gades3_profile_csc_values(v.values, nnz);
        if (prof.all_nonneg && prof.chosen_tier == 0) {
            if (try_binary_flash_knn_gpu(v.row_idx, indptr, v.values,
                                         n_features, n_samples, k, metric, block_size,
                                         out_indices, out_distances)) {
                return 0;
            }
        }
    }

    int B = (block_size > 0) ? std::min(block_size, n_samples) : std::min(2048, n_samples);
    flash_knn_init_host(n_samples, k, out_indices, out_distances);

    std::vector<double> tile((size_t)B * (size_t)B);
    int nb = (n_samples + B - 1) / B;
    int N = n_features;

    for (int bi = 0; bi < nb; ++bi) {
        int ca0 = bi * B, la = std::min(B, n_samples - ca0);
        FlashCscSlice sa = flash_knn_slice_csc(indptr, v.row_idx, v.values, ca0, la);
        int LA = la, NNZA = sa.nnz;
        for (int bj = bi; bj < nb; ++bj) {
            int cb0 = bj * B, lb = std::min(B, n_samples - cb0);
            if (bi == bj) {
                kGpuSparseSame[metric](sa.indices.data(), sa.indptr.data(), sa.data.data(),
                                       sa.indices.data(), sa.indptr.data(), sa.data.data(),
                                       tile.data(), &N, &LA, &LA, &NNZA, &NNZA);
                flash_knn_merge_tile_host(tile.data(), ca0, la, cb0, lb, k, false, out_indices, out_distances);
            } else {
                FlashCscSlice sb = flash_knn_slice_csc(indptr, v.row_idx, v.values, cb0, lb);
                int LB = lb, NNZB = sb.nnz;
                kGpuSparseDiff[metric](sa.indices.data(), sa.indptr.data(), sa.data.data(),
                                       sb.indices.data(), sb.indptr.data(), sb.data.data(),
                                       tile.data(), &N, &LA, &LB, &NNZA, &NNZB);
                flash_knn_merge_tile_host(tile.data(), ca0, la, cb0, lb, k, false, out_indices, out_distances);
                flash_knn_merge_tile_host(tile.data(), ca0, la, cb0, lb, k, true, out_indices, out_distances);
            }
        }
    }

    flash_knn_sort_rows_host(n_samples, k, out_indices, out_distances);
    return 0;
}

} // extern "C"
