#ifndef GADES3_MANHATTAN_CUH
#define GADES3_MANHATTAN_CUH

// GADES 3.0 Exact 3-Tier Sparse Manhattan (L1) Engine (0-bit exact):
//   For any non-negative vectors a, b >= 0:
//     ||a - b||_1 = ||a||_1 + ||b||_1 - 2 * sum_{g in I_a \cap I_b} min(a_g, b_g)
//   Tier 0 (Binary {0,1}): min(a_g, b_g) = a_g * b_g -> single INT8 IMMA GEMM.
//   Tier 1 (Integer Core-Tail {1..L}, L <= 15):
//     Reverse-Threshold Cumulative-Binary Theorem:
//       min(a, b) = sum_{r=1..L} I[a >= r] * I[b >= r]
//                   + I[a > L && b > L] * min(a - L, b - L)
//     Uses ONE F_pad x B_tile int8 buffer (r = L down to 1, each entry scattered
//     once, beta=1 accumulation into int32 Gram -> O(L) compute, 1x binary VRAM)
//     plus an exact gallop tail ONLY over T_a \cap T_b (no cross-terms!).
//   Tier 2 (Non-negative floats / wide ints): exact intersection-only gallop
//     over I_a \cap I_b (3.5x-6x fewer ops than union merge).
//
// Returns true if handled (all values >= 0 and GADES_DISABLE_GADES3 not set).
bool gades3_manhattan_try_sparse_same(
    const int* csc_i, const int* csc_p, const double* csc_x,
    double* result, int n_genes, int n_cells, int nnz);

bool gades3_manhattan_try_sparse_diff(
    const int* a_i, const int* a_p, const double* a_x,
    const int* b_i, const int* b_p, const double* b_x,
    double* result, int n_genes, int n_cells_a, int n_cells_b,
    int nnz_a, int nnz_b);

#endif // GADES3_MANHATTAN_CUH
