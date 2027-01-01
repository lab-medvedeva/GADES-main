#ifndef FLASH_KNN_CUH
#define FLASH_KNN_CUH

#include <cstdint>

// FlashGADES Matrix-Free Tiled Exact Top-K kNN Engine (0 bytes of C x C!).
//
// Computes exact pairwise distances across all cell pairs in tiles of size
// B x B (upper triangle only) and immediately merges each tile into O(C * k)
// top-k neighbor buffers (excluding self, deterministic tie-breaking by column
// index). Supports all 6 GADES metrics:
//   0=euclidean, 1=cosine, 2=pearson, 3=manhattan, 4=spearman, 5=kendall
//
// Outputs (row-major, shape n_samples x k, sorted ascending by distance):
//   out_indices   : int32_t[n_samples * k]
//   out_distances : double[n_samples * k]
//
// Returns 0 on success, negative error code on invalid arguments.

#ifdef __cplusplus
extern "C" {
#endif

int gades_flash_knn_dense_cpu(
    const double* X, int n_features, int n_samples,
    int k, int metric, int block_size,
    int32_t* out_indices, double* out_distances);

int gades_flash_knn_sparse_cpu(
    const int* indices, const int* indptr, const double* data,
    int n_features, int n_samples, int nnz,
    int k, int metric, int block_size,
    int32_t* out_indices, double* out_distances);

int gades_flash_knn_dense_gpu(
    const double* X, int n_features, int n_samples,
    int k, int metric, int block_size,
    int32_t* out_indices, double* out_distances);

int gades_flash_knn_sparse_gpu(
    const int* indices, const int* indptr, const double* data,
    int n_features, int n_samples, int nnz,
    int k, int metric, int block_size,
    int32_t* out_indices, double* out_distances);

#ifdef __cplusplus
}
#endif

#endif // FLASH_KNN_CUH
