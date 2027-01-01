#include "gades3_manhattan.cuh"
#include "gades3_common.cuh"
#include "gades3_kendall.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace {

struct ManhTail {
    std::vector<int32_t> ptr;
    std::vector<int32_t> row;
    std::vector<double> excess;
};

ManhTail extract_manh_tail(const G3CanonCSC& csc, int L) {
    ManhTail t;
    int C = csc.n_cells;
    t.ptr.resize(C + 1, 0);
    int tot = 0;
    for (int c = 0; c < C; ++c) {
        for (int k = csc.col_ptr[c]; k < csc.col_ptr[c + 1]; ++k) {
            if (csc.vals[k] > (double)L) ++tot;
        }
        t.ptr[c + 1] = tot;
    }
    t.row.resize(tot);
    t.excess.resize(tot);
    for (int c = 0; c < C; ++c) {
        int dst = t.ptr[c];
        for (int k = csc.col_ptr[c]; k < csc.col_ptr[c + 1]; ++k) {
            if (csc.vals[k] > (double)L) {
                t.row[dst] = csc.row_idx[k];
                t.excess[dst] = csc.vals[k] - (double)L;
                ++dst;
            }
        }
    }
    return t;
}

__device__ inline double g3m_intersect_min_sum(
    const int32_t* a_row, const double* a_val, int ia, int ea,
    const int32_t* b_row, const double* b_val, int ib, int eb)
{
    int na = ea - ia, nb = eb - ib;
    if (na <= 0 || nb <= 0) return 0.0;
    double sum = 0.0;
    if (na <= nb && nb > 4 * na) {
        int lo = ib;
        for (int p = ia; p < ea && lo < eb; ++p) {
            int pos = g3_gallop_find(b_row, lo, eb, a_row[p]);
            if (pos >= 0) sum += fmin(a_val[p], b_val[pos]);
        }
    } else if (nb < na && na > 4 * nb) {
        int lo = ia;
        for (int p = ib; p < eb && lo < ea; ++p) {
            int pos = g3_gallop_find(a_row, lo, ea, b_row[p]);
            if (pos >= 0) sum += fmin(a_val[pos], b_val[p]);
        }
    } else {
        while (ia < ea && ib < eb) {
            int ra = a_row[ia], rb = b_row[ib];
            if (ra < rb) ++ia;
            else if (rb < ra) ++ib;
            else { sum += fmin(a_val[ia], b_val[ib]); ++ia; ++ib; }
        }
    }
    return sum;
}

__global__ void g3m_scatter_threshold_block(
    const int32_t* col_ptr, const int32_t* row_idx, const double* vals,
    int32_t c0, int32_t len, int32_t F_pad,
    int32_t r_cur, int32_t is_top, int8_t* E_colmajor)
{
    int lc = blockIdx.x;
    if (lc >= len) return;
    int c = c0 + lc;
    int s = col_ptr[c], e = col_ptr[c + 1];
    int64_t base = (int64_t)lc * F_pad;
    double rf = (double)r_cur;
    for (int i = s + threadIdx.x; i < e; i += blockDim.x) {
        double v = vals[i];
        if (is_top ? (v >= rf) : (v == rf)) E_colmajor[base + row_idx[i]] = 1;
    }
}

__global__ void g3m_coretail_finalize(
    const int32_t* gram, int32_t ld_gram,
    const double* l1_a, const double* l1_b,
    const int32_t* at_ptr, const int32_t* at_row, const double* at_ex,
    const int32_t* bt_ptr, const int32_t* bt_row, const double* bt_ex,
    int32_t ca0, int32_t la, int32_t cb0, int32_t lb,
    int32_t has_tail, int32_t diag_tile, double* tile_out)
{
    int li = blockIdx.x * blockDim.x + threadIdx.x;
    int lj = blockIdx.y * blockDim.y + threadIdx.y;
    if (li >= la || lj >= lb) return;
    if (diag_tile && li > lj) return;
    int a = ca0 + li, b = cb0 + lj;

    double dist = 0.0;
    if (!diag_tile || li != lj) {
        double min_sum = (double)gram[(int64_t)lj * ld_gram + li];
        if (has_tail) {
            min_sum += g3m_intersect_min_sum(
                at_row, at_ex, at_ptr[a], at_ptr[a + 1],
                bt_row, bt_ex, bt_ptr[b], bt_ptr[b + 1]);
        }
        dist = l1_a[a] + l1_b[b] - 2.0 * min_sum;
        if (dist < 0.0) dist = 0.0;
    }
    tile_out[(int64_t)lj * la + li] = dist;
    if (diag_tile && li != lj) tile_out[(int64_t)li * la + lj] = dist;
}

__global__ void g3m_tier2_tile_kernel(
    const int32_t* a_ptr, const int32_t* a_row, const double* a_val, const double* l1_a,
    const int32_t* b_ptr, const int32_t* b_row, const double* b_val, const double* l1_b,
    int32_t ca0, int32_t la, int32_t cb0, int32_t lb,
    int32_t diag_tile, double* tile_out)
{
    int li = blockIdx.x * blockDim.x + threadIdx.x;
    int lj = blockIdx.y * blockDim.y + threadIdx.y;
    if (li >= la || lj >= lb) return;
    if (diag_tile && li > lj) return;
    int a = ca0 + li, b = cb0 + lj;

    double dist = 0.0;
    if (!diag_tile || li != lj) {
        double min_sum = g3m_intersect_min_sum(
            a_row, a_val, a_ptr[a], a_ptr[a + 1],
            b_row, b_val, b_ptr[b], b_ptr[b + 1]);
        dist = l1_a[a] + l1_b[b] - 2.0 * min_sum;
        if (dist < 0.0) dist = 0.0;
    }
    tile_out[(int64_t)lj * la + li] = dist;
    if (diag_tile && li != lj) tile_out[(int64_t)li * la + lj] = dist;
}

struct DevManhCSC {
    G3DeviceBuf<int32_t> ptr, row;
    G3DeviceBuf<double> val, l1;
    void upload(const G3CanonCSC& c) {
        ptr.upload(c.col_ptr); row.upload(c.row_idx);
        val.upload(c.vals); l1.upload(c.l1_norm);
    }
};

struct DevManhTail {
    G3DeviceBuf<int32_t> ptr, row;
    G3DeviceBuf<double> ex;
    void upload(const ManhTail& t) {
        ptr.upload(t.ptr); row.upload(t.row); ex.upload(t.excess);
    }
};

bool run_manh_coretail(const G3CanonCSC& A, const G3CanonCSC& B, bool same_block,
                       int n_genes, int L, double* result) {
    int F_pad = g3_pad16(n_genes);
    int m_a = A.n_cells, m_b = B.n_cells;

    ManhTail TA = extract_manh_tail(A, L);
    ManhTail TB = same_block ? ManhTail{} : extract_manh_tail(B, L);
    const ManhTail& TB_ref = same_block ? TA : TB;
    bool has_tail = (!TA.row.empty() || !TB_ref.row.empty());

    int max_b = (F_pad > 0) ? (int)((256ULL * 1024 * 1024) / (2ULL * F_pad)) : 4096;
    int B_tile = std::min(4096, std::max(64, (max_b / 16) * 16));
    B_tile = std::max(16, std::min(B_tile, g3_pad16(std::max(m_a, m_b))));

    DevManhCSC dA, dB;
    dA.upload(A);
    if (!same_block) dB.upload(B);
    const DevManhCSC& dB_ref = same_block ? dA : dB;

    DevManhTail dTA, dTB;
    if (has_tail) {
        dTA.upload(TA);
        if (!same_block) dTB.upload(TB);
    }
    const DevManhTail& dTB_ref = same_block ? dTA : dTB;

    G3DeviceBuf<int8_t> d_Ea, d_Eb;
    G3DeviceBuf<int32_t> d_gram;
    G3DeviceBuf<double> d_tile;
    d_Ea.alloc(std::max<size_t>(16, (size_t)F_pad * B_tile));
    d_Eb.alloc(std::max<size_t>(16, (size_t)F_pad * B_tile));
    d_gram.alloc((size_t)B_tile * B_tile);
    d_tile.alloc((size_t)B_tile * B_tile);
    std::vector<double> h_tile((size_t)B_tile * B_tile);

    cublasHandle_t handle = pc_cublas_handle();
    int nb_a = (m_a + B_tile - 1) / B_tile;
    int nb_b = (m_b + B_tile - 1) / B_tile;

    for (int bi = 0; bi < nb_a; ++bi) {
        int ca0 = bi * B_tile, la = std::min(B_tile, m_a - ca0);
        int la_pad = g3_pad16(la);
        if (L == 1) {
            d_Ea.zero((size_t)F_pad * la_pad);
            g3m_scatter_threshold_block<<<la, 256>>>(dA.ptr.data(), dA.row.data(), dA.val.data(), ca0, la, F_pad, 1, 1, d_Ea.data());
        }
        for (int bj = (same_block ? bi : 0); bj < nb_b; ++bj) {
            int cb0 = bj * B_tile, lb = std::min(B_tile, m_b - cb0);
            int lb_pad = g3_pad16(lb);
            bool diag_tile = (same_block && bi == bj);

            if (L == 1) {
                const int8_t* ptr_B = d_Ea.data();
                if (!diag_tile) {
                    d_Eb.zero((size_t)F_pad * lb_pad);
                    g3m_scatter_threshold_block<<<lb, 256>>>(dB_ref.ptr.data(), dB_ref.row.data(), dB_ref.val.data(), cb0, lb, F_pad, 1, 1, d_Eb.data());
                    ptr_B = d_Eb.data();
                }
                if (!g3_gemm_i8(handle, la_pad, lb_pad, F_pad, d_Ea.data(), ptr_B, d_gram.data(), 0))
                    return false;
            } else {
                d_Ea.zero((size_t)F_pad * la_pad);
                if (!diag_tile) d_Eb.zero((size_t)F_pad * lb_pad);
                for (int r = L; r >= 1; --r) {
                    int is_top = (r == L) ? 1 : 0;
                    g3m_scatter_threshold_block<<<la, 256>>>(dA.ptr.data(), dA.row.data(), dA.val.data(), ca0, la, F_pad, r, is_top, d_Ea.data());
                    const int8_t* ptr_B = d_Ea.data();
                    if (!diag_tile) {
                        g3m_scatter_threshold_block<<<lb, 256>>>(dB_ref.ptr.data(), dB_ref.row.data(), dB_ref.val.data(), cb0, lb, F_pad, r, is_top, d_Eb.data());
                        ptr_B = d_Eb.data();
                    }
                    if (!g3_gemm_i8(handle, la_pad, lb_pad, F_pad, d_Ea.data(), ptr_B, d_gram.data(), is_top ? 0 : 1))
                        return false;
                }
            }

            dim3 blk(16, 16), grd((la + 15) / 16, (lb + 15) / 16);
            g3m_coretail_finalize<<<grd, blk>>>(
                d_gram.data(), la_pad, dA.l1.data(), dB_ref.l1.data(),
                dTA.ptr.data(), dTA.row.data(), dTA.ex.data(),
                dTB_ref.ptr.data(), dTB_ref.row.data(), dTB_ref.ex.data(),
                ca0, la, cb0, lb, has_tail ? 1 : 0, diag_tile ? 1 : 0, d_tile.data());
            gpuErrchk(cudaPeekAtLastError());

            d_tile.download(h_tile.data(), (size_t)la * lb);
            g3_scatter_tile_to_host(h_tile.data(), ca0, la, cb0, lb, m_a, same_block, result);
        }
    }
    return true;
}

void run_manh_tier2_intersection(const G3CanonCSC& A, const G3CanonCSC& B,
                                 bool same_block, double* result) {
    int m_a = A.n_cells, m_b = B.n_cells;
    int B_tile = std::min(4096, std::max(m_a, m_b));

    DevManhCSC dA, dB;
    dA.upload(A);
    if (!same_block) dB.upload(B);
    const DevManhCSC& dB_ref = same_block ? dA : dB;

    G3DeviceBuf<double> d_tile;
    d_tile.alloc((size_t)B_tile * B_tile);
    std::vector<double> h_tile((size_t)B_tile * B_tile);

    int nb_a = (m_a + B_tile - 1) / B_tile;
    int nb_b = (m_b + B_tile - 1) / B_tile;
    for (int bi = 0; bi < nb_a; ++bi) {
        int ca0 = bi * B_tile, la = std::min(B_tile, m_a - ca0);
        for (int bj = (same_block ? bi : 0); bj < nb_b; ++bj) {
            int cb0 = bj * B_tile, lb = std::min(B_tile, m_b - cb0);
            bool diag_tile = (same_block && bi == bj);
            dim3 blk(16, 16), grd((la + 15) / 16, (lb + 15) / 16);
            g3m_tier2_tile_kernel<<<grd, blk>>>(
                dA.ptr.data(), dA.row.data(), dA.val.data(), dA.l1.data(),
                dB_ref.ptr.data(), dB_ref.row.data(), dB_ref.val.data(), dB_ref.l1.data(),
                ca0, la, cb0, lb, diag_tile ? 1 : 0, d_tile.data());
            gpuErrchk(cudaPeekAtLastError());

            d_tile.download(h_tile.data(), (size_t)la * lb);
            g3_scatter_tile_to_host(h_tile.data(), ca0, la, cb0, lb, m_a, same_block, result);
        }
    }
}

} // namespace

bool gades3_manhattan_try_sparse_same(
    const int* csc_i, const int* csc_p, const double* csc_x,
    double* result, int n_genes, int n_cells, int nnz)
{
    if (g3_disabled()) return false;
    if (n_cells <= 0) return true;
    Gades3KendallProfile prof = gades3_profile_csc_values(csc_x, nnz);
    if (!prof.all_nonneg) return false;

    PcKernelTimer _kt;
    G3CanonCSC A = g3_canonicalize_csc(csc_i, csc_p, csc_x, n_genes, n_cells, true);
    if (A.had_duplicates) prof = gades3_profile_csc_values(A.vals.data(), (int)A.vals.size());

    if (prof.chosen_tier <= 1 && (int64_t)prof.chosen_L * (int64_t)n_genes < 2000000000LL) {
        if (run_manh_coretail(A, A, true, n_genes, prof.chosen_L, result)) return true;
    }
    run_manh_tier2_intersection(A, A, true, result);
    return true;
}

bool gades3_manhattan_try_sparse_diff(
    const int* a_i, const int* a_p, const double* a_x,
    const int* b_i, const int* b_p, const double* b_x,
    double* result, int n_genes, int n_cells_a, int n_cells_b,
    int nnz_a, int nnz_b)
{
    if (g3_disabled()) return false;
    if (n_cells_a <= 0 || n_cells_b <= 0) return true;
    Gades3KendallProfile pa = gades3_profile_csc_values(a_x, nnz_a);
    Gades3KendallProfile pb = gades3_profile_csc_values(b_x, nnz_b);
    if (!pa.all_nonneg || !pb.all_nonneg) return false;

    PcKernelTimer _kt;
    G3CanonCSC A = g3_canonicalize_csc(a_i, a_p, a_x, n_genes, n_cells_a, true);
    G3CanonCSC B = g3_canonicalize_csc(b_i, b_p, b_x, n_genes, n_cells_b, true);
    if (A.had_duplicates) pa = gades3_profile_csc_values(A.vals.data(), (int)A.vals.size());
    if (B.had_duplicates) pb = gades3_profile_csc_values(B.vals.data(), (int)B.vals.size());

    int L = 0;
    if (pa.all_int && pb.all_int && pa.chosen_tier <= 1 && pb.chosen_tier <= 1) {
        L = (pa.max_val <= 1.0 && pb.max_val <= 1.0) ? 1 : std::max(pa.chosen_L, pb.chosen_L);
    }
    if (L >= 1 && (int64_t)L * (int64_t)n_genes < 2000000000LL) {
        if (run_manh_coretail(A, B, false, n_genes, L, result)) return true;
    }
    run_manh_tier2_intersection(A, B, false, result);
    return true;
}
