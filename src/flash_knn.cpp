#include "flash_knn.cuh"
#include "flash_knn_host.h"
#include "pc_csc.h"

#include <algorithm>
#include <vector>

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
                kDenseSame[metric](ptr_a, ptr_a, tile.data(), &N, &LA, &LA);
                flash_knn_merge_tile_host(tile.data(), ca0, la, cb0, lb, k, false, out_indices, out_distances);
            } else {
                double* ptr_b = const_cast<double*>(X + (size_t)cb0 * (size_t)n_features);
                kDenseDiff[metric](ptr_a, ptr_b, tile.data(), &N, &LA, &LB);
                flash_knn_merge_tile_host(tile.data(), ca0, la, cb0, lb, k, false, out_indices, out_distances);
                flash_knn_merge_tile_host(tile.data(), ca0, la, cb0, lb, k, true, out_indices, out_distances);
            }
        }
    }

    flash_knn_sort_rows_host(n_samples, k, out_indices, out_distances);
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
                kSparseSame[metric](sa.indices.data(), sa.indptr.data(), sa.data.data(),
                                    sa.indices.data(), sa.indptr.data(), sa.data.data(),
                                    tile.data(), &N, &LA, &LA, &NNZA, &NNZA);
                flash_knn_merge_tile_host(tile.data(), ca0, la, cb0, lb, k, false, out_indices, out_distances);
            } else {
                FlashCscSlice sb = flash_knn_slice_csc(indptr, v.row_idx, v.values, cb0, lb);
                int LB = lb, NNZB = sb.nnz;
                kSparseDiff[metric](sa.indices.data(), sa.indptr.data(), sa.data.data(),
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
