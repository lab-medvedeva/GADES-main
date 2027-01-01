#include "gades3_manhattan.cuh"
#include "gades3_kendall.cuh"
#include "pc_runtime.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <vector>
#include <cublas_v2.h>
#include <cuda_runtime.h>

namespace {

inline bool g3m_disabled() {
    const char* e = std::getenv("GADES_DISABLE_GADES3");
    return e && e[0] && e[0] != '0';
}

inline int g3m_pad16(int x) { return ((x + 15) / 16) * 16; }

struct ManhCSC {
    int n_genes = 0;
    int n_cells = 0;
    std::vector<int32_t> col_ptr;
    std::vector<int32_t> row_idx;
    std::vector<double> vals;
    std::vector<double> l1_norm;
};

ManhCSC build_nonneg_manh_csc(const int* idx, const int* ptr, const double* x,
                              int n_genes, int n_cells) {
    ManhCSC out;
    out.n_genes = n_genes;
    out.n_cells = n_cells;
    out.col_ptr.resize(n_cells + 1, 0);
    out.l1_norm.resize(n_cells, 0.0);
    int total = 0;
    for (int c = 0; c < n_cells; ++c) {
        int cnt = 0;
        double s = 0.0;
        for (int k = ptr[c]; k < ptr[c + 1]; ++k) {
            if (x[k] > 0.0) { ++cnt; s += x[k]; }
        }
        out.l1_norm[c] = s;
        total += cnt;
        out.col_ptr[c + 1] = total;
    }
    out.row_idx.resize(total);
    out.vals.resize(total);
    for (int c = 0; c < n_cells; ++c) {
        int dst = out.col_ptr[c];
        for (int k = ptr[c]; k < ptr[c + 1]; ++k) {
            if (x[k] > 0.0) {
                out.row_idx[dst] = idx[k];
                out.vals[dst] = x[k];
                ++dst;
            }
        }
    }
    return out;
}

struct ManhTailCSC {
    std::vector<int32_t> ptr;
    std::vector<int32_t> row;
    std::vector<double> excess; // val - L
};

ManhTailCSC extract_manh_tail(const ManhCSC& csc, int L) {
    ManhTailCSC t;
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

__device__ inline int g3m_gallop_find(const int32_t* rows, int& lo, int hi, int32_t target) {
    if (lo >= hi || rows[lo] > target) return -1;
    if (rows[lo] == target) return lo++;
    int step = 1, pos = lo;
    while (pos + step < hi && rows[pos + step] < target) { pos += step; step <<= 1; }
    int r = (pos + step < hi) ? (pos + step + 1) : hi;
    int l = pos + 1;
    while (l < r) { int mid = (l + r) >> 1; if (rows[mid] < target) l = mid + 1; else r = mid; }
    lo = l;
    if (lo < hi && rows[lo] == target) return lo++;
    return -1;
}

// Scatter entries for threshold r (r == L: x >= L; r < L: x == r) into int8 buffer.
__global__ void g3m_scatter_threshold_block(
    const int32_t* col_ptr, const int32_t* row_idx, const double* vals,
    int32_t c_start, int32_t c_len, int32_t F_pad,
    int32_t r_cur, int32_t is_top_level, int8_t* E_colmajor)
{
    int lc = blockIdx.x;
    if (lc >= c_len) return;
    int c = c_start + lc;
    int s = col_ptr[c], e = col_ptr[c + 1];
    int64_t base = (int64_t)lc * F_pad;
    double rf = (double)r_cur;
    for (int i = s + threadIdx.x; i < e; i += blockDim.x) {
        double v = vals[i];
        if (is_top_level ? (v >= rf) : (v == rf)) {
            E_colmajor[base + row_idx[i]] = 1;
        }
    }
}

__global__ void g3m_coretail_finalize(
    const int32_t* gram, int32_t ld_gram,
    const double* l1_a, const double* l1_b,
    const int32_t* at_ptr, const int32_t* at_row, const double* at_ex,
    const int32_t* bt_ptr, const int32_t* bt_row, const double* bt_ex,
    int32_t ca0, int32_t la, int32_t cb0, int32_t lb,
    int32_t m_a, int32_t has_tail, int32_t same_block,
    double* out_colmajor)
{
    int li = blockIdx.x * blockDim.x + threadIdx.x;
    int lj = blockIdx.y * blockDim.y + threadIdx.y;
    if (li >= la || lj >= lb) return;
    int a = ca0 + li, b = cb0 + lj;
    if (same_block && a > b) return;

    double dist = 0.0;
    if (!same_block || a != b) {
        double min_sum = (double)gram[(int64_t)lj * ld_gram + li];
        if (has_tail) {
            int ia = at_ptr[a], ea = at_ptr[a + 1];
            int ib = bt_ptr[b], eb = bt_ptr[b + 1];
            int na = ea - ia, nb = eb - ib;
            if (na > 0 && nb > 0) {
                if (na <= nb && nb > 4 * na) {
                    int lo = ib;
                    for (int p = ia; p < ea; ++p) {
                        int pos = g3m_gallop_find(bt_row, lo, eb, at_row[p]);
                        if (pos >= 0) min_sum += fmin(at_ex[p], bt_ex[pos]);
                        if (lo >= eb) break;
                    }
                } else if (nb < na && na > 4 * nb) {
                    int lo = ia;
                    for (int p = ib; p < eb; ++p) {
                        int pos = g3m_gallop_find(at_row, lo, ea, bt_row[p]);
                        if (pos >= 0) min_sum += fmin(at_ex[pos], bt_ex[p]);
                        if (lo >= ea) break;
                    }
                } else {
                    while (ia < ea && ib < eb) {
                        int ra = at_row[ia], rb = bt_row[ib];
                        if (ra < rb) ++ia;
                        else if (rb < ra) ++ib;
                        else {
                            min_sum += fmin(at_ex[ia], bt_ex[ib]);
                            ++ia; ++ib;
                        }
                    }
                }
            }
        }
        dist = l1_a[a] + l1_b[b] - 2.0 * min_sum;
        if (dist < 0.0) dist = 0.0;
    }

    out_colmajor[(int64_t)b * m_a + a] = dist;
    if (same_block && a != b) {
        out_colmajor[(int64_t)a * m_a + b] = dist;
    }
}

__global__ void g3m_tier2_intersection_kernel(
    const int32_t* a_ptr, const int32_t* a_row, const double* a_val, const double* l1_a,
    const int32_t* b_ptr, const int32_t* b_row, const double* b_val, const double* l1_b,
    int32_t m_a, int32_t m_b, int32_t same_block, double* out_colmajor)
{
    int a = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y * blockDim.y + threadIdx.y;
    if (a >= m_a || b >= m_b) return;
    if (same_block && a > b) return;

    double dist = 0.0;
    if (!same_block || a != b) {
        int ia = a_ptr[a], ea = a_ptr[a + 1];
        int ib = b_ptr[b], eb = b_ptr[b + 1];
        int na = ea - ia, nb = eb - ib;
        double min_sum = 0.0;
        if (na > 0 && nb > 0) {
            if (na <= nb && nb > 4 * na) {
                int lo = ib;
                for (int p = ia; p < ea; ++p) {
                    int pos = g3m_gallop_find(b_row, lo, eb, a_row[p]);
                    if (pos >= 0) min_sum += fmin(a_val[p], b_val[pos]);
                    if (lo >= eb) break;
                }
            } else if (nb < na && na > 4 * nb) {
                int lo = ia;
                for (int p = ib; p < eb; ++p) {
                    int pos = g3m_gallop_find(a_row, lo, ea, b_row[p]);
                    if (pos >= 0) min_sum += fmin(a_val[pos], b_val[p]);
                    if (lo >= ea) break;
                }
            } else {
                while (ia < ea && ib < eb) {
                    int ra = a_row[ia], rb = b_row[ib];
                    if (ra < rb) ++ia;
                    else if (rb < ra) ++ib;
                    else {
                        min_sum += fmin(a_val[ia], b_val[ib]);
                        ++ia; ++ib;
                    }
                }
            }
        }
        dist = l1_a[a] + l1_b[b] - 2.0 * min_sum;
        if (dist < 0.0) dist = 0.0;
    }

    out_colmajor[(int64_t)b * m_a + a] = dist;
    if (same_block && a != b) {
        out_colmajor[(int64_t)a * m_a + b] = dist;
    }
}

void run_manh_coretail(const ManhCSC& A, const ManhCSC& B, bool same_block,
                       int n_genes, int L, double* result) {
    int F = n_genes, F_pad = g3m_pad16(F);
    int m_a = A.n_cells, m_b = B.n_cells;

    ManhTailCSC TA = (L > 0) ? extract_manh_tail(A, L) : ManhTailCSC{};
    ManhTailCSC TB = (L > 0 && !same_block) ? extract_manh_tail(B, L) : ManhTailCSC{};
    const ManhTailCSC& TB_ref = same_block ? TA : TB;
    bool has_tail = (!TA.row.empty() || !TB_ref.row.empty());

    // 1x binary VRAM footprint regardless of L!
    int max_b_f = (F_pad > 0) ? (int)((256ULL * 1024 * 1024) / (2ULL * F_pad)) : 4096;
    int B_tile = std::min(4096, std::max(64, (max_b_f / 16) * 16));
    B_tile = std::min(B_tile, g3m_pad16(std::max(m_a, m_b)));
    if (B_tile < 16) B_tile = 16;

    int32_t *d_ap = nullptr, *d_ai = nullptr;
    double *d_ax = nullptr, *d_al1 = nullptr;
    int32_t *d_bp = nullptr, *d_bi = nullptr;
    double *d_bx = nullptr, *d_bl1 = nullptr;

    gpuMallocChk(&d_ap, (size_t)(m_a + 1) * sizeof(int32_t));
    gpuMallocChk(&d_ai, std::max<size_t>(1, A.row_idx.size()) * sizeof(int32_t));
    gpuMallocChk(&d_ax, std::max<size_t>(1, A.vals.size()) * sizeof(double));
    gpuMallocChk(&d_al1, (size_t)m_a * sizeof(double));
    cudaMemcpy(d_ap, A.col_ptr.data(), (size_t)(m_a + 1) * sizeof(int32_t), cudaMemcpyHostToDevice);
    if (!A.row_idx.empty()) {
        cudaMemcpy(d_ai, A.row_idx.data(), A.row_idx.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
        cudaMemcpy(d_ax, A.vals.data(), A.vals.size() * sizeof(double), cudaMemcpyHostToDevice);
    }
    cudaMemcpy(d_al1, A.l1_norm.data(), (size_t)m_a * sizeof(double), cudaMemcpyHostToDevice);

    if (same_block) {
        d_bp = d_ap; d_bi = d_ai; d_bx = d_ax; d_bl1 = d_al1;
    } else {
        gpuMallocChk(&d_bp, (size_t)(m_b + 1) * sizeof(int32_t));
        gpuMallocChk(&d_bi, std::max<size_t>(1, B.row_idx.size()) * sizeof(int32_t));
        gpuMallocChk(&d_bx, std::max<size_t>(1, B.vals.size()) * sizeof(double));
        gpuMallocChk(&d_bl1, (size_t)m_b * sizeof(double));
        cudaMemcpy(d_bp, B.col_ptr.data(), (size_t)(m_b + 1) * sizeof(int32_t), cudaMemcpyHostToDevice);
        if (!B.row_idx.empty()) {
            cudaMemcpy(d_bi, B.row_idx.data(), B.row_idx.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
            cudaMemcpy(d_bx, B.vals.data(), B.vals.size() * sizeof(double), cudaMemcpyHostToDevice);
        }
        cudaMemcpy(d_bl1, B.l1_norm.data(), (size_t)m_b * sizeof(double), cudaMemcpyHostToDevice);
    }

    int32_t *d_atp = nullptr, *d_atr = nullptr, *d_btp = nullptr, *d_btr = nullptr;
    double *d_atex = nullptr, *d_btex = nullptr;
    if (has_tail) {
        gpuMallocChk(&d_atp, (size_t)(m_a + 1) * sizeof(int32_t));
        gpuMallocChk(&d_atr, std::max<size_t>(1, TA.row.size()) * sizeof(int32_t));
        gpuMallocChk(&d_atex, std::max<size_t>(1, TA.excess.size()) * sizeof(double));
        cudaMemcpy(d_atp, TA.ptr.data(), (size_t)(m_a + 1) * sizeof(int32_t), cudaMemcpyHostToDevice);
        if (!TA.row.empty()) {
            cudaMemcpy(d_atr, TA.row.data(), TA.row.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
            cudaMemcpy(d_atex, TA.excess.data(), TA.excess.size() * sizeof(double), cudaMemcpyHostToDevice);
        }
        if (same_block) {
            d_btp = d_atp; d_btr = d_atr; d_btex = d_atex;
        } else {
            gpuMallocChk(&d_btp, (size_t)(m_b + 1) * sizeof(int32_t));
            gpuMallocChk(&d_btr, std::max<size_t>(1, TB.row.size()) * sizeof(int32_t));
            gpuMallocChk(&d_btex, std::max<size_t>(1, TB.excess.size()) * sizeof(double));
            cudaMemcpy(d_btp, TB.ptr.data(), (size_t)(m_b + 1) * sizeof(int32_t), cudaMemcpyHostToDevice);
            if (!TB.row.empty()) {
                cudaMemcpy(d_btr, TB.row.data(), TB.row.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
                cudaMemcpy(d_btex, TB.excess.data(), TB.excess.size() * sizeof(double), cudaMemcpyHostToDevice);
            }
        }
    }

    int8_t *d_Ea = nullptr, *d_Eb = nullptr;
    int32_t* d_gram = nullptr;
    double* d_out = nullptr;
    gpuMallocChk(&d_Ea, std::max<size_t>(16, (size_t)F_pad * B_tile));
    gpuMallocChk(&d_Eb, std::max<size_t>(16, (size_t)F_pad * B_tile));
    gpuMallocChk(&d_gram, (size_t)B_tile * B_tile * sizeof(int32_t));
    gpuMallocChk(&d_out, (size_t)m_a * m_b * sizeof(double));

    cublasHandle_t handle = pc_cublas_handle();
    int32_t alpha = 1;

    int nb_a = (m_a + B_tile - 1) / B_tile;
    int nb_b = (m_b + B_tile - 1) / B_tile;
    for (int bi = 0; bi < nb_a; ++bi) {
        int ca0 = bi * B_tile, la = std::min(B_tile, m_a - ca0);
        int la_pad = g3m_pad16(la);
        if (L == 1) {
            cudaMemset(d_Ea, 0, (size_t)F_pad * la_pad);
            g3m_scatter_threshold_block<<<la, 256>>>(d_ap, d_ai, d_ax, ca0, la, F_pad, 1, 1, d_Ea);
        }

        int bj_start = same_block ? bi : 0;
        for (int bj = bj_start; bj < nb_b; ++bj) {
            int cb0 = bj * B_tile, lb = std::min(B_tile, m_b - cb0);
            int lb_pad = g3m_pad16(lb);
            bool diag_same = (same_block && bi == bj);

            if (L == 1) {
                const int8_t* ptr_B = d_Ea;
                if (!diag_same) {
                    cudaMemset(d_Eb, 0, (size_t)F_pad * lb_pad);
                    g3m_scatter_threshold_block<<<lb, 256>>>(d_bp, d_bi, d_bx, cb0, lb, F_pad, 1, 1, d_Eb);
                    ptr_B = d_Eb;
                }
                int32_t beta0 = 0;
                cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N,
                             la_pad, lb_pad, F_pad,
                             &alpha, d_Ea, CUDA_R_8I, F_pad,
                             ptr_B, CUDA_R_8I, F_pad,
                             &beta0, d_gram, CUDA_R_32I, la_pad,
                             CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            } else {
                cudaMemset(d_Ea, 0, (size_t)F_pad * la_pad);
                if (!diag_same) cudaMemset(d_Eb, 0, (size_t)F_pad * lb_pad);
                for (int r = L; r >= 1; --r) {
                    int is_top = (r == L) ? 1 : 0;
                    g3m_scatter_threshold_block<<<la, 256>>>(d_ap, d_ai, d_ax, ca0, la, F_pad, r, is_top, d_Ea);
                    const int8_t* ptr_B = d_Ea;
                    if (!diag_same) {
                        g3m_scatter_threshold_block<<<lb, 256>>>(d_bp, d_bi, d_bx, cb0, lb, F_pad, r, is_top, d_Eb);
                        ptr_B = d_Eb;
                    }
                    int32_t beta_r = is_top ? 0 : 1;
                    cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N,
                                 la_pad, lb_pad, F_pad,
                                 &alpha, d_Ea, CUDA_R_8I, F_pad,
                                 ptr_B, CUDA_R_8I, F_pad,
                                 &beta_r, d_gram, CUDA_R_32I, la_pad,
                                 CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                }
            }

            dim3 blk(16, 16);
            dim3 grd((la + 15) / 16, (lb + 15) / 16);
            g3m_coretail_finalize<<<grd, blk>>>(
                d_gram, la_pad, d_al1, d_bl1,
                d_atp, d_atr, d_atex, d_btp, d_btr, d_btex,
                ca0, la, cb0, lb, m_a, has_tail ? 1 : 0, same_block ? 1 : 0, d_out);
            gpuErrchk(cudaPeekAtLastError());
        }
    }

    cudaMemcpy(result, d_out, (size_t)m_a * m_b * sizeof(double), cudaMemcpyDeviceToHost);

    if (d_atp) { cudaFree(d_atp); cudaFree(d_atr); cudaFree(d_atex); }
    if (!same_block && d_btp) { cudaFree(d_btp); cudaFree(d_btr); cudaFree(d_btex); }
    cudaFree(d_out); cudaFree(d_gram); cudaFree(d_Ea); cudaFree(d_Eb);
    cudaFree(d_ap); cudaFree(d_ai); cudaFree(d_ax); cudaFree(d_al1);
    if (!same_block) { cudaFree(d_bp); cudaFree(d_bi); cudaFree(d_bx); cudaFree(d_bl1); }
}

void run_manh_tier2_intersection(const ManhCSC& A, const ManhCSC& B, bool same_block,
                                 double* result) {
    int m_a = A.n_cells, m_b = B.n_cells;
    int32_t *d_ap = nullptr, *d_ai = nullptr, *d_bp = nullptr, *d_bi = nullptr;
    double *d_ax = nullptr, *d_al1 = nullptr, *d_bx = nullptr, *d_bl1 = nullptr, *d_out = nullptr;

    gpuMallocChk(&d_ap, (size_t)(m_a + 1) * sizeof(int32_t));
    gpuMallocChk(&d_ai, std::max<size_t>(1, A.row_idx.size()) * sizeof(int32_t));
    gpuMallocChk(&d_ax, std::max<size_t>(1, A.vals.size()) * sizeof(double));
    gpuMallocChk(&d_al1, (size_t)m_a * sizeof(double));
    cudaMemcpy(d_ap, A.col_ptr.data(), (size_t)(m_a + 1) * sizeof(int32_t), cudaMemcpyHostToDevice);
    if (!A.row_idx.empty()) {
        cudaMemcpy(d_ai, A.row_idx.data(), A.row_idx.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
        cudaMemcpy(d_ax, A.vals.data(), A.vals.size() * sizeof(double), cudaMemcpyHostToDevice);
    }
    cudaMemcpy(d_al1, A.l1_norm.data(), (size_t)m_a * sizeof(double), cudaMemcpyHostToDevice);

    if (same_block) {
        d_bp = d_ap; d_bi = d_ai; d_bx = d_ax; d_bl1 = d_al1;
    } else {
        gpuMallocChk(&d_bp, (size_t)(m_b + 1) * sizeof(int32_t));
        gpuMallocChk(&d_bi, std::max<size_t>(1, B.row_idx.size()) * sizeof(int32_t));
        gpuMallocChk(&d_bx, std::max<size_t>(1, B.vals.size()) * sizeof(double));
        gpuMallocChk(&d_bl1, (size_t)m_b * sizeof(double));
        cudaMemcpy(d_bp, B.col_ptr.data(), (size_t)(m_b + 1) * sizeof(int32_t), cudaMemcpyHostToDevice);
        if (!B.row_idx.empty()) {
            cudaMemcpy(d_bi, B.row_idx.data(), B.row_idx.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
            cudaMemcpy(d_bx, B.vals.data(), B.vals.size() * sizeof(double), cudaMemcpyHostToDevice);
        }
        cudaMemcpy(d_bl1, B.l1_norm.data(), (size_t)m_b * sizeof(double), cudaMemcpyHostToDevice);
    }

    gpuMallocChk(&d_out, (size_t)m_a * m_b * sizeof(double));
    dim3 blk(16, 16);
    dim3 grd((m_a + 15) / 16, (m_b + 15) / 16);
    g3m_tier2_intersection_kernel<<<grd, blk>>>(
        d_ap, d_ai, d_ax, d_al1, d_bp, d_bi, d_bx, d_bl1,
        m_a, m_b, same_block ? 1 : 0, d_out);
    gpuErrchk(cudaPeekAtLastError());

    cudaMemcpy(result, d_out, (size_t)m_a * m_b * sizeof(double), cudaMemcpyDeviceToHost);

    cudaFree(d_out);
    cudaFree(d_ap); cudaFree(d_ai); cudaFree(d_ax); cudaFree(d_al1);
    if (!same_block) { cudaFree(d_bp); cudaFree(d_bi); cudaFree(d_bx); cudaFree(d_bl1); }
}

} // namespace

bool gades3_manhattan_try_sparse_same(
    const int* csc_i, const int* csc_p, const double* csc_x,
    double* result, int n_genes, int n_cells, int nnz)
{
    if (g3m_disabled()) return false;
    if (n_cells <= 0) return true;
    Gades3KendallProfile prof = gades3_profile_csc_values(csc_x, nnz);
    if (!prof.all_nonneg) return false;

    PcKernelTimer _kt;
    ManhCSC A = build_nonneg_manh_csc(csc_i, csc_p, csc_x, n_genes, n_cells);
    if (prof.chosen_tier <= 1 && (int64_t)prof.chosen_L * (int64_t)n_genes < 2000000000LL) {
        run_manh_coretail(A, A, true, n_genes, prof.chosen_L, result);
    } else {
        run_manh_tier2_intersection(A, A, true, result);
    }
    return true;
}

bool gades3_manhattan_try_sparse_diff(
    const int* a_i, const int* a_p, const double* a_x,
    const int* b_i, const int* b_p, const double* b_x,
    double* result, int n_genes, int n_cells_a, int n_cells_b,
    int nnz_a, int nnz_b)
{
    if (g3m_disabled()) return false;
    if (n_cells_a <= 0 || n_cells_b <= 0) return true;
    Gades3KendallProfile pa = gades3_profile_csc_values(a_x, nnz_a);
    Gades3KendallProfile pb = gades3_profile_csc_values(b_x, nnz_b);
    if (!pa.all_nonneg || !pb.all_nonneg) return false;

    PcKernelTimer _kt;
    ManhCSC A = build_nonneg_manh_csc(a_i, a_p, a_x, n_genes, n_cells_a);
    ManhCSC B = build_nonneg_manh_csc(b_i, b_p, b_x, n_genes, n_cells_b);
    int L = 0;
    if (pa.all_int && pb.all_int && pa.chosen_tier <= 1 && pb.chosen_tier <= 1) {
        L = (pa.max_val <= 1.0 && pb.max_val <= 1.0) ? 1 : std::max(pa.chosen_L, pb.chosen_L);
    }
    if (L >= 1 && (int64_t)L * (int64_t)n_genes < 2000000000LL) {
        run_manh_coretail(A, B, false, n_genes, L, result);
    } else {
        run_manh_tier2_intersection(A, B, false, result);
    }
    return true;
}
