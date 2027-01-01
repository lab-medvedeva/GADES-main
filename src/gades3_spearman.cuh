#ifndef GADES3_SPEARMAN_CUH
#define GADES3_SPEARMAN_CUH

// GADES 3.0 Sparse Tensor-Core / cuBLAS Spearman Engine:
//   Uses exact shifted-rank representation v_c[g] = rank_c[g] - zr_c (which is
//   identically 0 off support) + tiled cuBLAS SGEMM V_a^T V_b + rank-1 offset
//   (-F * zr_a * zr_b). Defaults to full FP32 SGEMM (error < 1e-6) to preserve
//   strict C-ABI parity (atol=1e-5); set GADES_SPEARMAN_TF32=1 for TF32 mode.
//
// Handles arbitrary signed sparse matrices, explicit zeros, and ties.
bool gades3_spearman_try_sparse_same(
    const int* csc_i, const int* csc_p, const double* csc_x,
    double* result, int n_genes, int n_cells, int nnz);

bool gades3_spearman_try_sparse_diff(
    const int* a_i, const int* a_p, const double* a_x,
    const int* b_i, const int* b_p, const double* b_x,
    double* result, int n_genes, int n_cells_a, int n_cells_b,
    int nnz_a, int nnz_b);

#endif // GADES3_SPEARMAN_CUH
