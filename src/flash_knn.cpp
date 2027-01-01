#include "flash_knn.cuh"
#include "pc_csc.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

extern "C" {
void matrix_Euclidean_distance_same_block_cpu(double*, double*, double*, int*, int*, int*);
void matrix_Euclidean_distance_different_blocks_cpu(double*, double*, double*, int*, int*, int*);
void matrix_Cosine_distance_same_block_cpu(double*, double*, double*, int*, int*, int*);
void matrix_Cosine_distance_different_blocks_cpu(double*, double*, double*, int*, int*, int*);
void matrix_Pearson_distance_same_block_cpu(double*, double*, double*, int*, int*, int*);
void matrix_Pearson_distance_different_blocks_cpu(double*, double*, double*, int*, int*, int*);
void matrix_Manhattan_distance_same_block_cpu(double*, double*, double*, int*, int*, int*);
void matrix_Manhattan_distance_different_blocks_cpu(double*, double*, double*, int*, int*, int*);
void matrix_Spearman_distance_same_block_cpu(double*, double*, double*, int*, int*, int*);
void matrix_Spearman_distance_different_blocks_cpu(double*, double*, double*, int*, int*, int*);
void matrix_Kendall_distance_same_block_cpu(double*, double*, double*, int*, int*, int*);
void matrix_Kendall_distance_different_blocks_cpu(double*, double*, double*, int*, int*, int*);

void matrix_Euclidean_sparse_per_cell_pair_distance_same_block_cpu(
    int*, int*, double*, int*, int*, double*, double*, int*, int*, int*, int*, int*);
void matrix_Euclidean_sparse_per_cell_pair_distance_different_blocks_cpu(
    int*, int*, double*, int*, int*, double*, double*, int*, int*, int*, int*, int*);
void matrix_Cosine_sparse_per_cell_pair_distance_same_block_cpu(
    int*, int*, double*, int*, int*, double*, double*, int*, int*, int*, int*, int*);
void matrix_Cosine_sparse_per_cell_pair_distance_different_blocks_cpu(
    int*, int*, double*, int*, int*, double*, double*, int*, int*, int*, int*, int*);
void matrix_Pearson_sparse_per_cell_pair_distance_same_block_cpu(
    int*, int*, double*, int*, int*, double*, double*, int*, int*, int*, int*, int*);
void matrix_Pearson_sparse_per_cell_pair_distance_different_blocks_cpu(
    int*, int*, double*, int*, int*, double*, double*, int*, int*, int*, int*, int*);
void matrix_Manhattan_sparse_per_cell_pair_distance_same_block_cpu(
    int*, int*, double*, int*, int*, double*, double*, int*, int*, int*, int*, int*);
void matrix_Manhattan_sparse_per_cell_pair_distance_different_blocks_cpu(
    int*, int*, double*, int*, int*, double*, double*, int*, int*, int*, int*, int*);
void matrix_Spearman_sparse_per_cell_pair_distance_same_block_cpu(
    int*, int*, double*, int*, int*, double*, double*, int*, int*, int*, int*, int*);
void matrix_Spearman_sparse_per_cell_pair_distance_different_blocks_cpu(
    int*, int*, double*, int*, int*, double*, double*, int*, int*, int*, int*, int*);
void matrix_Kendall_sparse_per_cell_pair_distance_same_block_cpu(
    int*, int*, double*, int*, int*, double*, double*, int*, int*, int*, int*, int*);
void matrix_Kendall_sparse_per_cell_pair_distance_different_blocks_cpu(
    int*, int*, double*, int*, int*, double*, double*, int*, int*, int*, int*, int*);
}

namespace {

typedef void (*cpu_dense_fn)(double*, double*, double*, int*, int*, int*);
typedef void (*cpu_sparse_fn)(int*, int*, double*, int*, int*, double*,
                              double*, int*, int*, int*, int*, int*);

static cpu_dense_fn kDenseSame[6] = {
    matrix_Euclidean_distance_same_block_cpu,
    matrix_Cosine_distance_same_block_cpu,
    matrix_Pearson_distance_same_block_cpu,
    matrix_Manhattan_distance_same_block_cpu,
    matrix_Spearman_distance_same_block_cpu,
    matrix_Kendall_distance_same_block_cpu,
};
static cpu_dense_fn kDenseDiff[6] = {
    matrix_Euclidean_distance_different_blocks_cpu,
    matrix_Cosine_distance_different_blocks_cpu,
    matrix_Pearson_distance_different_blocks_cpu,
    matrix_Manhattan_distance_different_blocks_cpu,
    matrix_Spearman_distance_different_blocks_cpu,
    matrix_Kendall_distance_different_blocks_cpu,
};
static cpu_sparse_fn kSparseSame[6] = {
    matrix_Euclidean_sparse_per_cell_pair_distance_same_block_cpu,
    matrix_Cosine_sparse_per_cell_pair_distance_same_block_cpu,
    matrix_Pearson_sparse_per_cell_pair_distance_same_block_cpu,
    matrix_Manhattan_sparse_per_cell_pair_distance_same_block_cpu,
    matrix_Spearman_sparse_per_cell_pair_distance_same_block_cpu,
    matrix_Kendall_sparse_per_cell_pair_distance_same_block_cpu,
};
static cpu_sparse_fn kSparseDiff[6] = {
    matrix_Euclidean_sparse_per_cell_pair_distance_different_blocks_cpu,
    matrix_Cosine_sparse_per_cell_pair_distance_different_blocks_cpu,
    matrix_Pearson_sparse_per_cell_pair_distance_different_blocks_cpu,
    matrix_Manhattan_sparse_per_cell_pair_distance_different_blocks_cpu,
    matrix_Spearman_sparse_per_cell_pair_distance_different_blocks_cpu,
    matrix_Kendall_sparse_per_cell_pair_distance_different_blocks_cpu,
};

inline bool is_better(double d, int32_t idx, double cur_d, int32_t cur_idx) {
    if (std::isnan(d)) return false;
    if (std::isnan(cur_d)) return true;
    return (d < cur_d) || (d == cur_d && idx < cur_idx);
}

void init_topk_host(int n_samples, int k, int32_t* out_idx, double* out_dist) {
    const double inf = std::numeric_limits<double>::infinity();
    const size_t total = (size_t)n_samples * (size_t)k;
    std::fill(out_idx, out_idx + total, INT32_MAX);
    std::fill(out_dist, out_dist + total, inf);
}

// Merge column-major tile (la x lb) into top-k buffers.
void merge_tile_host(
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

        int worst_p = 0;
        for (int t = 1; t < k; ++t) {
            if (is_better(r_dist[worst_p], r_idx[worst_p], r_dist[t], r_idx[t])) {
                worst_p = t;
            }
        }
        double worst_d = r_dist[worst_p];
        int32_t worst_i = r_idx[worst_p];

        for (int lc = 0; lc < n_cols; ++lc) {
            int c_glob = col_base + lc;
            if (c_glob == r_glob) continue;
            double d = transpose_view
                ? tile[(size_t)lr * (size_t)la + (size_t)lc]
                : tile[(size_t)lc * (size_t)la + (size_t)lr];
            if (is_better(d, c_glob, worst_d, worst_i)) {
                r_dist[worst_p] = d;
                r_idx[worst_p] = c_glob;
                worst_p = 0;
                for (int t = 1; t < k; ++t) {
                    if (is_better(r_dist[worst_p], r_idx[worst_p], r_dist[t], r_idx[t])) {
                        worst_p = t;
                    }
                }
                worst_d = r_dist[worst_p];
                worst_i = r_idx[worst_p];
            }
        }
    }
}

void sort_topk_rows_host(int n_samples, int k, int32_t* out_idx, double* out_dist) {
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < n_samples; ++r) {
        size_t off = (size_t)r * (size_t)k;
        std::vector<std::pair<double, int32_t>> pairs(k);
        for (int t = 0; t < k; ++t) {
            pairs[t] = {out_dist[off + t], out_idx[off + t]};
        }
        std::sort(pairs.begin(), pairs.end(),
                  [](const std::pair<double, int32_t>& a, const std::pair<double, int32_t>& b) {
                      return is_better(a.first, a.second, b.first, b.second);
                  });
        for (int t = 0; t < k; ++t) {
            out_dist[off + t] = pairs[t].first;
            out_idx[off + t] = pairs[t].second;
        }
    }
}

struct CscSlice {
    std::vector<int> indptr;
    std::vector<int> indices;
    std::vector<double> data;
    int nnz = 0;
};

CscSlice slice_csc_cols(const int* indptr, const int* indices, const double* data,
                        int c0, int len) {
    CscSlice s;
    s.indptr.resize(len + 1);
    int base = indptr[c0];
    int end = indptr[c0 + len];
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

int gades_flash_knn_dense_cpu(
    const double* X, int n_features, int n_samples,
    int k, int metric, int block_size,
    int32_t* out_indices, double* out_distances)
{
    if (metric < 0 || metric > 5) return -1;
    if (n_features < 1 || n_samples < 2 || k < 1 || k >= n_samples) return -2;

    int B = (block_size > 0) ? std::min(block_size, n_samples) : std::min(1024, n_samples);
    init_topk_host(n_samples, k, out_indices, out_distances);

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
                kDenseSame[metric](ptr_a, ptr_a, tile.data(), &N, &LA, &LA);
                merge_tile_host(tile.data(), ca0, la, cb0, lb, k, false, out_indices, out_distances);
            } else {
                double* ptr_b = const_cast<double*>(X + (size_t)cb0 * (size_t)n_features);
                int LA = la, LB = lb;
                kDenseDiff[metric](ptr_a, ptr_b, tile.data(), &N, &LA, &LB);
                merge_tile_host(tile.data(), ca0, la, cb0, lb, k, false, out_indices, out_distances);
                merge_tile_host(tile.data(), ca0, la, cb0, lb, k, true, out_indices, out_distances);
            }
        }
    }

    sort_topk_rows_host(n_samples, k, out_indices, out_distances);
    return 0;
}

int gades_flash_knn_sparse_cpu(
    const int* indices, const int* indptr, const double* data,
    int n_features, int n_samples, int nnz,
    int k, int metric, int block_size,
    int32_t* out_indices, double* out_distances)
{
    if (metric < 0 || metric > 5) return -1;
    if (n_features < 1 || n_samples < 2 || k < 1 || k >= n_samples) return -2;

    PcCscView v = pc_csc_canonical(indptr, indices, data, n_samples, nnz, "gades_flash_knn_sparse_cpu");
    int B = (block_size > 0) ? std::min(block_size, n_samples) : std::min(1024, n_samples);
    init_topk_host(n_samples, k, out_indices, out_distances);

    std::vector<double> tile((size_t)B * (size_t)B);
    int nb = (n_samples + B - 1) / B;
    int N = n_features;

    for (int bi = 0; bi < nb; ++bi) {
        int ca0 = bi * B, la = std::min(B, n_samples - ca0);
        CscSlice sa = slice_csc_cols(indptr, v.row_idx, v.values, ca0, la);
        int LA = la, NNZA = sa.nnz;
        for (int bj = bi; bj < nb; ++bj) {
            int cb0 = bj * B, lb = std::min(B, n_samples - cb0);
            if (bi == bj) {
                kSparseSame[metric](sa.indices.data(), sa.indptr.data(), sa.data.data(),
                                    sa.indices.data(), sa.indptr.data(), sa.data.data(),
                                    tile.data(), &N, &LA, &LA, &NNZA, &NNZA);
                merge_tile_host(tile.data(), ca0, la, cb0, lb, k, false, out_indices, out_distances);
            } else {
                CscSlice sb = slice_csc_cols(indptr, v.row_idx, v.values, cb0, lb);
                int LB = lb, NNZB = sb.nnz;
                kSparseDiff[metric](sa.indices.data(), sa.indptr.data(), sa.data.data(),
                                    sb.indices.data(), sb.indptr.data(), sb.data.data(),
                                    tile.data(), &N, &LA, &LB, &NNZA, &NNZB);
                merge_tile_host(tile.data(), ca0, la, cb0, lb, k, false, out_indices, out_distances);
                merge_tile_host(tile.data(), ca0, la, cb0, lb, k, true, out_indices, out_distances);
            }
        }
    }

    sort_topk_rows_host(n_samples, k, out_indices, out_distances);
    return 0;
}

} // extern "C"
