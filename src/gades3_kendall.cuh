#ifndef GADES3_KENDALL_CUH
#define GADES3_KENDALL_CUH

#include <cstdint>

// GADES 3.0 Exact 3-Tier Sparse Kendall Engine (0-bit exact vs Knight/Fenwick):
//   Tier 0: Binary {0,1} via INT8 IMMA Tensor Cores (cublasGemmEx CUBLAS_COMPUTE_32I).
//           disc(a, b) = (nnz_a - m_ab) * (nnz_b - m_ab), 64-bit overflow-free.
//   Tier 1: Non-negative integer Core-Tail {1..L} via INT8 IMMA + Gallop tail
//           over Q_a = T_a \cap I_b, Q_b = T_b \cap I_a, Q_ab = T_a \cap T_b.
//   Tier 2: Non-negative float/wide-int via Intersection-Only exact Kendall
//           over M = I_a \cap I_b with precomputed per-cell gt(g).
//
// Returns true if handled (all values non-negative and GADES_DISABLE_GADES3 not set).
// Returns false for matrices with negative entries so caller falls back to signed PCP.
bool gades3_kendall_try_sparse_same(
    const int* csc_i, const int* csc_p, const double* csc_x,
    double* result, int n_genes, int n_cells, int nnz);

bool gades3_kendall_try_sparse_diff(
    const int* a_i, const int* a_p, const double* a_x,
    const int* b_i, const int* b_p, const double* b_x,
    double* result, int n_genes, int n_cells_a, int n_cells_b,
    int nnz_a, int nnz_b);

// Device-tile helper used by FlashGADES matrix-free kNN (writes column-major
// float64 distances of shape m_a x m_b directly to d_tile_out on GPU, 0 host sync).
// Expects pre-classified non-negative CSC on host/device; returns false if signed.
struct Gades3KendallProfile {
    bool all_nonneg;
    bool all_int;
    double max_val;
    int chosen_tier; // 0 = binary, 1 = core-tail, 2 = intersection, -1 = signed fallback
    int chosen_L;    // 1 for binary, 3/7/15 for core-tail, 0 otherwise
};

Gades3KendallProfile gades3_profile_csc_values(const double* x, int nnz);

#endif // GADES3_KENDALL_CUH
