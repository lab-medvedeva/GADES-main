#include "gades3_kendall.cuh"
#include "pc_runtime.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <vector>
#include <cublas_v2.h>
#include <cuda_runtime.h>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

inline bool gades3_disabled() {
    const char* e = std::getenv("GADES_DISABLE_GADES3");
    return e && e[0] && e[0] != '0';
}

inline int pad16(int x) { return ((x + 15) / 16) * 16; }

struct CleanCSC {
    int n_genes = 0;
    int n_cells = 0;
    std::vector<int32_t> col_ptr;
    std::vector<int32_t> row_idx;
    std::vector<double> vals;
    std::vector<int32_t> nnz_col;
};

// Strip explicit zeros (x == 0.0) while preserving sorted row order within each column.
CleanCSC filter_positive_csc(const int* idx, const int* ptr, const double* x,
                             int n_genes, int n_cells) {
    CleanCSC out;
    out.n_genes = n_genes;
    out.n_cells = n_cells;
    out.col_ptr.resize(n_cells + 1, 0);
    out.nnz_col.resize(n_cells, 0);
    int total = 0;
    for (int c = 0; c < n_cells; ++c) {
        int cnt = 0;
        for (int k = ptr[c]; k < ptr[c + 1]; ++k) {
            if (x[k] > 0.0) ++cnt;
        }
        out.nnz_col[c] = cnt;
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

struct TailCSC {
    std::vector<int32_t> ptr;
    std::vector<int32_t> row;
    std::vector<double> val;
    std::vector<int32_t> gt;
    int max_tail_col = 0;
};

// Extract entries > threshold (threshold = 0 for Tier 2 all-positive, or L for Tier 1 tail)
// and compute per-cell gt[k] = |{h in same extracted column : val[h] > val[k]}|.
TailCSC build_tail_with_gt(const CleanCSC& csc, double threshold) {
    TailCSC t;
    int C = csc.n_cells;
    t.ptr.resize(C + 1, 0);
    for (int c = 0; c < C; ++c) {
        int cnt = 0;
        for (int k = csc.col_ptr[c]; k < csc.col_ptr[c + 1]; ++k) {
            if (csc.vals[k] > threshold) ++cnt;
        }
        t.ptr[c + 1] = t.ptr[c] + cnt;
        if (cnt > t.max_tail_col) t.max_tail_col = cnt;
    }
    int tot = t.ptr[C];
    t.row.resize(tot);
    t.val.resize(tot);
    t.gt.resize(tot);

    #pragma omp parallel for schedule(dynamic, 32)
    for (int c = 0; c < C; ++c) {
        int s = t.ptr[c];
        int n = t.ptr[c + 1] - s;
        if (n == 0) continue;
        int dst = s;
        std::vector<std::pair<double, int>> order;
        order.reserve(n);
        for (int k = csc.col_ptr[c]; k < csc.col_ptr[c + 1]; ++k) {
            if (csc.vals[k] > threshold) {
                t.row[dst] = csc.row_idx[k];
                t.val[dst] = csc.vals[k];
                order.push_back({csc.vals[k], dst});
                ++dst;
            }
        }
        std::sort(order.begin(), order.end(),
                  [](const std::pair<double, int>& a, const std::pair<double, int>& b) {
                      return a.first > b.first;
                  });
        int i = 0;
        while (i < n) {
            int j = i + 1;
            while (j < n && order[j].first == order[i].first) ++j;
            for (int k = i; k < j; ++k) t.gt[order[k].second] = i;
            i = j;
        }
    }
    return t;
}

// ─── Device helpers (double precision for 0-bit tie fidelity) ───

__device__ inline void g3k_sift_down(double* ka, double* kb, int n, int root) {
    while (true) {
        int child = 2 * root + 1;
        if (child >= n) break;
        if (child + 1 < n && (ka[child] < ka[child + 1] ||
            (ka[child] == ka[child + 1] && kb[child] < kb[child + 1])))
            ++child;
        if (ka[root] < ka[child] || (ka[root] == ka[child] && kb[root] < kb[child])) {
            double ta = ka[root]; ka[root] = ka[child]; ka[child] = ta;
            double tb = kb[root]; kb[root] = kb[child]; kb[child] = tb;
            root = child;
        } else break;
    }
}

__device__ inline void g3k_sort_pairs(double* ka, double* kb, int n) {
    if (n <= 24) {
        for (int i = 1; i < n; ++i) {
            double a = ka[i], b = kb[i];
            int j = i - 1;
            while (j >= 0 && (ka[j] > a || (ka[j] == a && kb[j] > b))) {
                ka[j + 1] = ka[j]; kb[j + 1] = kb[j]; --j;
            }
            ka[j + 1] = a; kb[j + 1] = b;
        }
        return;
    }
    for (int i = n / 2 - 1; i >= 0; --i) g3k_sift_down(ka, kb, n, i);
    for (int end = n - 1; end > 0; --end) {
        double ta = ka[0]; ka[0] = ka[end]; ka[end] = ta;
        double tb = kb[0]; kb[0] = kb[end]; kb[end] = tb;
        g3k_sift_down(ka, kb, end, 0);
    }
}

__device__ inline void g3k_sort_d(double* a, int n) {
    if (n <= 24) {
        for (int i = 1; i < n; ++i) {
            double v = a[i]; int j = i - 1;
            while (j >= 0 && a[j] > v) { a[j + 1] = a[j]; --j; }
            a[j + 1] = v;
        }
        return;
    }
    for (int i = n / 2 - 1; i >= 0; --i) {
        int r = i;
        while (true) {
            int c = 2 * r + 1;
            if (c >= n) break;
            if (c + 1 < n && a[c] < a[c + 1]) ++c;
            if (a[r] < a[c]) { double t = a[r]; a[r] = a[c]; a[c] = t; r = c; } else break;
        }
    }
    for (int end = n - 1; end > 0; --end) {
        double t = a[0]; a[0] = a[end]; a[end] = t;
        int r = 0;
        while (true) {
            int c = 2 * r + 1;
            if (c >= end) break;
            if (c + 1 < end && a[c] < a[c + 1]) ++c;
            if (a[r] < a[c]) { double t2 = a[r]; a[r] = a[c]; a[c] = t2; r = c; } else break;
        }
    }
}

__device__ inline int g3k_lb(const double* a, int n, double x) {
    int l = 0, r = n;
    while (l < r) { int m = (l + r) >> 1; if (a[m] < x) l = m + 1; else r = m; }
    return l;
}

__device__ inline int g3k_gallop_find(const int32_t* rows, int& lo, int hi, int32_t target) {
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

__device__ inline int64_t g3k_fenwick_disc(double* va, double* vb, double* ub, int32_t* bit, int m,
                                           int64_t* out_pa = nullptr, int64_t* out_pb = nullptr) {
    if (m <= 1) {
        if (out_pa) *out_pa = 0;
        if (out_pb) *out_pb = 0;
        return 0;
    }
    if (m <= 20 && !out_pa && !out_pb) {
        int64_t disc = 0;
        for (int i = 0; i < m; ++i) {
            double ai = va[i], bi = vb[i];
            for (int j = i + 1; j < m; ++j) {
                double aj = va[j], bj = vb[j];
                if ((ai > aj && bi < bj) || (ai < aj && bi > bj)) ++disc;
            }
        }
        return disc;
    }
    for (int i = 0; i < m; ++i) ub[i] = vb[i];
    g3k_sort_d(ub, m);
    int nb = 0;
    int64_t ties_b = 0;
    for (int i = 0; i < m; ) {
        int j = i + 1;
        while (j < m && ub[j] == ub[i]) ++j;
        int64_t c = j - i;
        ties_b += c * (c - 1) / 2;
        ub[nb++] = ub[i];
        i = j;
    }
    g3k_sort_pairs(va, vb, m);
    for (int i = 0; i <= nb; ++i) bit[i] = 0;
    int64_t disc = 0, ties_a = 0;
    int inserted = 0;
    for (int s = 0; s < m; ) {
        int e = s + 1;
        while (e < m && va[e] == va[s]) ++e;
        int64_t c = e - s;
        ties_a += c * (c - 1) / 2;
        for (int i = s; i < e; ++i) {
            int r = g3k_lb(ub, nb, vb[i]) + 1;
            int sum = 0;
            for (int idx = r; idx > 0; idx -= idx & -idx) sum += bit[idx];
            disc += (inserted - sum);
        }
        for (int i = s; i < e; ++i) {
            int r = g3k_lb(ub, nb, vb[i]) + 1;
            for (int idx = r; idx <= nb; idx += idx & -idx) bit[idx] += 1;
        }
        inserted += (e - s);
        s = e;
    }
    int64_t total_m = (int64_t)m * (m - 1) / 2;
    if (out_pa) *out_pa = total_m - ties_a;
    if (out_pb) *out_pb = total_m - ties_b;
    return disc;
}

__device__ inline int64_t g3k_tail_half_corr(double* v_tail, double* b_other, int q, int P) {
    if (q <= 1) return 0;
    g3k_sort_pairs(v_tail, b_other, q);
    int64_t ties = 0, cross = 0;
    int32_t seen[18];
    for (int i = 0; i <= P; ++i) seen[i] = 0;
    for (int e = q; e > 0; ) {
        int s = e - 1;
        while (s > 0 && v_tail[s - 1] == v_tail[e - 1]) --s;
        int64_t cnt = e - s;
        ties += cnt * (cnt - 1) / 2;
        for (int i = s; i < e; ++i) {
            int bi = (int)b_other[i];
            int acc = 0;
            for (int t = 1; t < bi; ++t) acc += seen[t];
            cross += acc;
        }
        for (int i = s; i < e; ++i) seen[(int)b_other[i]] += 1;
        e = s;
    }
    return cross - ((int64_t)q * (q - 1) / 2 - ties);
}

// ─── Tier 0: Binary {0,1} kernels ───

__global__ void g3k_build_binary_block(
    const int32_t* col_ptr, const int32_t* row_idx,
    int32_t c_start, int32_t c_len, int32_t F_pad, int8_t* B_colmajor)
{
    int lc = blockIdx.x;
    if (lc >= c_len) return;
    int c = c_start + lc;
    int s = col_ptr[c], e = col_ptr[c + 1];
    int64_t base = (int64_t)lc * F_pad;
    for (int i = s + threadIdx.x; i < e; i += blockDim.x) {
        B_colmajor[base + row_idx[i]] = 1;
    }
}

__global__ void g3k_binary_finalize(
    const int32_t* gram, int32_t ld_gram,
    const int32_t* nnz_a, const int32_t* nnz_b,
    int32_t ca0, int32_t la, int32_t cb0, int32_t lb,
    int32_t m_a, int32_t same_block, double inv_pairs,
    double* out_colmajor)
{
    int li = blockIdx.x * blockDim.x + threadIdx.x;
    int lj = blockIdx.y * blockDim.y + threadIdx.y;
    if (li >= la || lj >= lb) return;
    int a = ca0 + li, b = cb0 + lj;
    if (same_block && a > b) return;
    double val = 0.0;
    if (!same_block || a != b) {
        int64_t m = (int64_t)gram[(int64_t)lj * ld_gram + li];
        int64_t disc = ((int64_t)nnz_a[a] - m) * ((int64_t)nnz_b[b] - m);
        val = (double)disc * inv_pairs;
    }
    out_colmajor[(int64_t)b * m_a + a] = val;
    if (same_block && a != b) {
        out_colmajor[(int64_t)a * m_a + b] = val;
    }
}

// ─── Tier 1: Core-Tail {1..L} kernels ───

__global__ void g3k_build_coretail_block(
    const int32_t* col_ptr, const int32_t* row_idx, const double* vals,
    int32_t c_start, int32_t c_len, int32_t F_pad, int32_t L, int8_t* E_colmajor)
{
    int lc = blockIdx.x;
    if (lc >= c_len) return;
    int c = c_start + lc;
    int s = col_ptr[c], e = col_ptr[c + 1];
    int P = L + 1;
    for (int i = s + threadIdx.x; i < e; i += blockDim.x) {
        int v = (int)vals[i];
        int b = (v <= L) ? v : P;
        int64_t col_idx = (int64_t)lc * P + (b - 1);
        E_colmajor[col_idx * F_pad + row_idx[i]] = 1;
    }
}

__global__ void g3k_precompute_marginals(
    const int32_t* col_ptr, const double* vals, int32_t C, int32_t L, int32_t* marg)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    int P = L + 1;
    for (int r = 0; r < P; ++r) marg[(int64_t)c * P + r] = 0;
    for (int i = col_ptr[c]; i < col_ptr[c + 1]; ++i) {
        int v = (int)vals[i];
        int b = (v <= L) ? v : P;
        marg[(int64_t)c * P + (b - 1)] += 1;
    }
}

__global__ void g3k_coretail_finalize(
    const int32_t* gram, int32_t ld_gram,
    const int32_t* a_marg, const int32_t* b_marg,
    const int32_t* a_ptr, const int32_t* a_row, const double* a_val,
    const int32_t* b_ptr, const int32_t* b_row, const double* b_val,
    const int32_t* at_ptr, const int32_t* at_row, const double* at_val, const int32_t* at_gt,
    const int32_t* bt_ptr, const int32_t* bt_row, const double* bt_val, const int32_t* bt_gt,
    int32_t ca0, int32_t la, int32_t cb0, int32_t lb,
    int32_t m_a, int32_t L, int32_t has_tail, int32_t same_block,
    int32_t t_cap, int64_t num_slots, double inv_pairs,
    double* scratch_d, int32_t* scratch_i, double* out_colmajor)
{
    int64_t slot = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    bool diag_tile = (same_block && ca0 == cb0);
    int64_t n_tasks = diag_tile ? ((int64_t)la * (la - 1) / 2) : ((int64_t)la * lb);
    int P = L + 1;

    double* buf1 = has_tail ? (scratch_d + slot * (3LL * t_cap)) : nullptr;
    double* buf2 = has_tail ? (buf1 + t_cap) : nullptr;
    double* buf3 = has_tail ? (buf2 + t_cap) : nullptr;
    int32_t* bit = has_tail ? (scratch_i + slot * (int64_t)(t_cap + 1)) : nullptr;

    if (diag_tile) {
        for (int64_t d = slot; d < la; d += num_slots) {
            int g = ca0 + (int)d;
            out_colmajor[(int64_t)g * m_a + g] = 0.0;
        }
    }

    for (int64_t tid = slot; tid < n_tasks; tid += num_slots) {
        int li, lj;
        if (diag_tile) {
            double d = 0.5 * (double)(2 * la - 1) -
                       sqrt(0.25 * (double)(2 * la - 1) * (2 * la - 1) - 2.0 * (double)tid);
            li = (int)floor(d);
            while ((int64_t)li * (2 * la - li - 1) / 2 > tid) --li;
            while ((int64_t)(li + 1) * (2 * la - (li + 1) - 1) / 2 <= tid) ++li;
            lj = li + 1 + (int)(tid - (int64_t)li * (2 * la - li - 1) / 2);
        } else {
            li = (int)(tid / lb);
            lj = (int)(tid - (int64_t)li * lb);
        }
        int a = ca0 + li, b = cb0 + lj;

        int32_t N[17][17];
        int32_t col_sum[17];
        for (int s = 0; s <= P; ++s) col_sum[s] = 0;
        for (int r = 1; r <= P; ++r) {
            int row_sum = 0;
            int64_t g_col = (int64_t)(lj * P);
            int64_t g_row = (int64_t)(li * P + (r - 1));
            for (int s = 1; s <= P; ++s) {
                int32_t v = gram[(g_col + (s - 1)) * (int64_t)ld_gram + g_row];
                N[r][s] = v;
                row_sum += v;
                col_sum[s] += v;
            }
            N[r][0] = a_marg[(int64_t)a * P + (r - 1)] - row_sum;
        }
        N[0][0] = 0;
        for (int s = 1; s <= P; ++s) N[0][s] = b_marg[(int64_t)b * P + (s - 1)] - col_sum[s];

        int64_t disc = 0;
        int32_t pref_r[17];
        for (int s = 0; s <= P; ++s) pref_r[s] = 0;
        for (int r = 1; r <= P; ++r) {
            int32_t suff = 0;
            for (int s = P; s >= 0; --s) {
                pref_r[s] += suff;
                suff += N[r - 1][s];
            }
            for (int s = 0; s < P; ++s) {
                if (N[r][s]) disc += (int64_t)N[r][s] * (int64_t)pref_r[s];
            }
        }

        if (has_tail) {
            int32_t qa_known = 0, qb_known = 0;
            for (int t = 1; t <= P; ++t) { qa_known += N[P][t]; qb_known += N[t][P]; }

            int ta_s = at_ptr[a], ta_e = at_ptr[a + 1];
            if (qa_known > 0 && ta_s < ta_e) {
                int ib_lo = b_ptr[b], ib_hi = b_ptr[b + 1];
                int qa = 0;
                int64_t sum_gta = 0;
                for (int ia = ta_s; ia < ta_e && qa < qa_known; ++ia) {
                    int pos = g3k_gallop_find(b_row, ib_lo, ib_hi, at_row[ia]);
                    if (pos >= 0) {
                        int bv = (int)b_val[pos];
                        buf1[qa] = at_val[ia];
                        buf2[qa] = (double)((bv <= L) ? bv : P);
                        sum_gta += (int64_t)at_gt[ia];
                        ++qa;
                    }
                    if (ib_lo >= ib_hi) break;
                }
                disc += sum_gta + g3k_tail_half_corr(buf1, buf2, qa, P);
            }

            int tb_s = bt_ptr[b], tb_e = bt_ptr[b + 1];
            if (qb_known > 0 && tb_s < tb_e) {
                int ia_lo = a_ptr[a], ia_hi = a_ptr[a + 1];
                int qb = 0;
                int64_t sum_gtb = 0;
                for (int ib = tb_s; ib < tb_e && qb < qb_known; ++ib) {
                    int pos = g3k_gallop_find(a_row, ia_lo, ia_hi, bt_row[ib]);
                    if (pos >= 0) {
                        int av = (int)a_val[pos];
                        buf1[qb] = bt_val[ib];
                        buf2[qb] = (double)((av <= L) ? av : P);
                        sum_gtb += (int64_t)bt_gt[ib];
                        ++qb;
                    }
                    if (ia_lo >= ia_hi) break;
                }
                disc += sum_gtb + g3k_tail_half_corr(buf1, buf2, qb, P);
            }

            if (N[P][P] >= 2) {
                int ia = ta_s, ib = tb_s, qab = 0;
                while (ia < ta_e && ib < tb_e && qab < N[P][P]) {
                    int ra = at_row[ia], rb = bt_row[ib];
                    if (ra < rb) ++ia;
                    else if (rb < ra) ++ib;
                    else {
                        buf1[qab] = at_val[ia];
                        buf2[qab] = bt_val[ib];
                        ++qab; ++ia; ++ib;
                    }
                }
                disc += g3k_fenwick_disc(buf1, buf2, buf3, bit, qab);
            }
        }

        double val = (double)disc * inv_pairs;
        out_colmajor[(int64_t)b * m_a + a] = val;
        if (same_block) {
            out_colmajor[(int64_t)a * m_a + b] = val;
        }
    }
}

// ─── Tier 2: Intersection-Only exact Kendall (non-negative floats / wide ints) ───

__global__ void g3k_tier2_intersection_kernel(
    const int32_t* a_ptr, const int32_t* a_row, const double* a_val, const int32_t* a_gt,
    const int32_t* b_ptr, const int32_t* b_row, const double* b_val, const int32_t* b_gt,
    int32_t m_a, int32_t m_b, int32_t same_block, int32_t m_cap, int64_t num_slots,
    double inv_pairs, double* scratch_d, int32_t* scratch_i, double* out_colmajor)
{
    int64_t slot = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t n_tasks = same_block ? ((int64_t)m_a * (m_a - 1) / 2) : ((int64_t)m_a * m_b);
    double* va = scratch_d + slot * (3LL * m_cap);
    double* vb = va + m_cap;
    double* ub = vb + m_cap;
    int32_t* bit = scratch_i + slot * (int64_t)(m_cap + 1);

    if (same_block) {
        for (int64_t d = slot; d < m_a; d += num_slots) {
            out_colmajor[(int64_t)d * m_a + d] = 0.0;
        }
    }

    for (int64_t tid = slot; tid < n_tasks; tid += num_slots) {
        int a, b;
        if (same_block) {
            double d = 0.5 * (double)(2 * m_a - 1) -
                       sqrt(0.25 * (double)(2 * m_a - 1) * (2 * m_a - 1) - 2.0 * (double)tid);
            a = (int)floor(d);
            while ((int64_t)a * (2 * m_a - a - 1) / 2 > tid) --a;
            while ((int64_t)(a + 1) * (2 * m_a - (a + 1) - 1) / 2 <= tid) ++a;
            b = a + 1 + (int)(tid - (int64_t)a * (2 * m_a - a - 1) / 2);
        } else {
            a = (int)(tid / m_b);
            b = (int)(tid - (int64_t)a * m_b);
        }

        int ia = a_ptr[a], ea = a_ptr[a + 1];
        int ib = b_ptr[b], eb = b_ptr[b + 1];
        int na = ea - ia, nb = eb - ib;
        int m = 0;
        int64_t sum_gt = 0;

        if (na > 0 && nb > 0) {
            if (na <= nb && (nb > 4 * na)) {
                int lo = ib;
                for (int p = ia; p < ea; ++p) {
                    int pos = g3k_gallop_find(b_row, lo, eb, a_row[p]);
                    if (pos >= 0) {
                        va[m] = a_val[p]; vb[m] = b_val[pos];
                        sum_gt += (int64_t)a_gt[p] + (int64_t)b_gt[pos];
                        ++m;
                    }
                    if (lo >= eb) break;
                }
            } else if (nb < na && (na > 4 * nb)) {
                int lo = ia;
                for (int p = ib; p < eb; ++p) {
                    int pos = g3k_gallop_find(a_row, lo, ea, b_row[p]);
                    if (pos >= 0) {
                        va[m] = a_val[pos]; vb[m] = b_val[p];
                        sum_gt += (int64_t)a_gt[pos] + (int64_t)b_gt[p];
                        ++m;
                    }
                    if (lo >= ea) break;
                }
            } else {
                while (ia < ea && ib < eb) {
                    int ra = a_row[ia], rb = b_row[ib];
                    if (ra < rb) ++ia;
                    else if (rb < ra) ++ib;
                    else {
                        va[m] = a_val[ia]; vb[m] = b_val[ib];
                        sum_gt += (int64_t)a_gt[ia] + (int64_t)b_gt[ib];
                        ++m; ++ia; ++ib;
                    }
                }
            }
        }

        int64_t n10 = (int64_t)na - m;
        int64_t n01 = (int64_t)nb - m;
        int64_t pa = 0, pb = 0;
        int64_t dmm = g3k_fenwick_disc(va, vb, ub, bit, m, &pa, &pb);
        int64_t disc = n10 * n01 + sum_gt - pa - pb + dmm;
        double val = (double)disc * inv_pairs;
        out_colmajor[(int64_t)b * m_a + a] = val;
        if (same_block) {
            out_colmajor[(int64_t)a * m_a + b] = val;
        }
    }
}

// ─── Host drivers ───

void run_tier0_binary(const CleanCSC& A, const CleanCSC& B, bool same_block,
                      int n_genes, double* result) {
    int F = n_genes, F_pad = pad16(F);
    int m_a = A.n_cells, m_b = B.n_cells;
    double inv_pairs = (F >= 2) ? (2.0 / ((double)F * (double)(F - 1))) : 0.0;

    // Choose tile width so 2 * F_pad * B_tile <= 256 MiB and B_tile^2 * 4 <= 256 MiB.
    int max_b_by_f = (F_pad > 0) ? (int)((256ULL * 1024 * 1024) / (2ULL * F_pad)) : 4096;
    int B_tile = std::min(4096, std::max(64, (max_b_by_f / 16) * 16));
    B_tile = std::min(B_tile, pad16(std::max(m_a, m_b)));
    if (B_tile < 16) B_tile = 16;

    int32_t *d_ap = nullptr, *d_ai = nullptr, *d_annz = nullptr;
    int32_t *d_bp = nullptr, *d_bi = nullptr, *d_bnnz = nullptr;
    gpuMallocChk(&d_ap, (size_t)(m_a + 1) * sizeof(int32_t));
    gpuMallocChk(&d_ai, std::max<size_t>(1, A.row_idx.size()) * sizeof(int32_t));
    gpuMallocChk(&d_annz, (size_t)m_a * sizeof(int32_t));
    cudaMemcpy(d_ap, A.col_ptr.data(), (size_t)(m_a + 1) * sizeof(int32_t), cudaMemcpyHostToDevice);
    if (!A.row_idx.empty())
        cudaMemcpy(d_ai, A.row_idx.data(), A.row_idx.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_annz, A.nnz_col.data(), (size_t)m_a * sizeof(int32_t), cudaMemcpyHostToDevice);

    if (same_block) {
        d_bp = d_ap; d_bi = d_ai; d_bnnz = d_annz;
    } else {
        gpuMallocChk(&d_bp, (size_t)(m_b + 1) * sizeof(int32_t));
        gpuMallocChk(&d_bi, std::max<size_t>(1, B.row_idx.size()) * sizeof(int32_t));
        gpuMallocChk(&d_bnnz, (size_t)m_b * sizeof(int32_t));
        cudaMemcpy(d_bp, B.col_ptr.data(), (size_t)(m_b + 1) * sizeof(int32_t), cudaMemcpyHostToDevice);
        if (!B.row_idx.empty())
            cudaMemcpy(d_bi, B.row_idx.data(), B.row_idx.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
        cudaMemcpy(d_bnnz, B.nnz_col.data(), (size_t)m_b * sizeof(int32_t), cudaMemcpyHostToDevice);
    }

    int8_t *d_Ba = nullptr, *d_Bb = nullptr;
    int32_t* d_gram = nullptr;
    double* d_out = nullptr;
    size_t b_bytes = (size_t)F_pad * B_tile;
    gpuMallocChk(&d_Ba, std::max<size_t>(16, b_bytes));
    gpuMallocChk(&d_Bb, std::max<size_t>(16, b_bytes));
    gpuMallocChk(&d_gram, (size_t)B_tile * B_tile * sizeof(int32_t));
    gpuMallocChk(&d_out, (size_t)m_a * m_b * sizeof(double));

    cublasHandle_t handle = pc_cublas_handle();
    int32_t alpha = 1, beta = 0;

    int nb_a = (m_a + B_tile - 1) / B_tile;
    int nb_b = (m_b + B_tile - 1) / B_tile;
    for (int bi = 0; bi < nb_a; ++bi) {
        int ca0 = bi * B_tile, la = std::min(B_tile, m_a - ca0);
        int la_pad = pad16(la);
        cudaMemset(d_Ba, 0, (size_t)F_pad * la_pad);
        g3k_build_binary_block<<<la, 256>>>(d_ap, d_ai, ca0, la, F_pad, d_Ba);

        int bj_start = same_block ? bi : 0;
        for (int bj = bj_start; bj < nb_b; ++bj) {
            int cb0 = bj * B_tile, lb = std::min(B_tile, m_b - cb0);
            int lb_pad = pad16(lb);
            const int8_t* ptr_B = d_Ba;
            if (!same_block || bj != bi) {
                cudaMemset(d_Bb, 0, (size_t)F_pad * lb_pad);
                g3k_build_binary_block<<<lb, 256>>>(d_bp, d_bi, cb0, lb, F_pad, d_Bb);
                ptr_B = d_Bb;
            }
            cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N,
                         la_pad, lb_pad, F_pad,
                         &alpha, d_Ba, CUDA_R_8I, F_pad,
                         ptr_B, CUDA_R_8I, F_pad,
                         &beta, d_gram, CUDA_R_32I, la_pad,
                         CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

            dim3 blk(16, 16);
            dim3 grd((la + 15) / 16, (lb + 15) / 16);
            g3k_binary_finalize<<<grd, blk>>>(
                d_gram, la_pad, d_annz, d_bnnz,
                ca0, la, cb0, lb, m_a, same_block ? 1 : 0, inv_pairs, d_out);
            gpuErrchk(cudaPeekAtLastError());
        }
    }

    cudaMemcpy(result, d_out, (size_t)m_a * m_b * sizeof(double), cudaMemcpyDeviceToHost);

    cudaFree(d_out); cudaFree(d_gram); cudaFree(d_Ba); cudaFree(d_Bb);
    cudaFree(d_ap); cudaFree(d_ai); cudaFree(d_annz);
    if (!same_block) { cudaFree(d_bp); cudaFree(d_bi); cudaFree(d_bnnz); }
}

void run_tier1_coretail(const CleanCSC& A, const CleanCSC& B, bool same_block,
                        int n_genes, int L, double* result) {
    int F = n_genes, F_pad = pad16(F), P = L + 1;
    int m_a = A.n_cells, m_b = B.n_cells;
    double inv_pairs = (F >= 2) ? (2.0 / ((double)F * (double)(F - 1))) : 0.0;

    TailCSC TA = build_tail_with_gt(A, (double)L);
    TailCSC TB = same_block ? TailCSC{} : build_tail_with_gt(B, (double)L);
    const TailCSC& TB_ref = same_block ? TA : TB;
    bool has_tail = (!TA.row.empty() || !TB_ref.row.empty());
    int t_cap = std::max(1, std::max(TA.max_tail_col, TB_ref.max_tail_col));

    // Keep 2 * F_pad * P * B_tile <= 256 MiB and (P * B_tile)^2 * 4 <= 256 MiB.
    int max_b_f = (F_pad > 0) ? (int)((256ULL * 1024 * 1024) / (2ULL * F_pad * P)) : 512;
    int max_b_g = 8192 / P;
    int B_tile = std::min(std::min(max_b_f, max_b_g), std::max(m_a, m_b));
    B_tile = std::max(16, (B_tile / 16) * 16);

    int32_t *d_ap = nullptr, *d_ai = nullptr, *d_amarg = nullptr;
    double *d_ax = nullptr;
    int32_t *d_bp = nullptr, *d_bi = nullptr, *d_bmarg = nullptr;
    double *d_bx = nullptr;

    gpuMallocChk(&d_ap, (size_t)(m_a + 1) * sizeof(int32_t));
    gpuMallocChk(&d_ai, std::max<size_t>(1, A.row_idx.size()) * sizeof(int32_t));
    gpuMallocChk(&d_ax, std::max<size_t>(1, A.vals.size()) * sizeof(double));
    gpuMallocChk(&d_amarg, (size_t)m_a * P * sizeof(int32_t));
    cudaMemcpy(d_ap, A.col_ptr.data(), (size_t)(m_a + 1) * sizeof(int32_t), cudaMemcpyHostToDevice);
    if (!A.row_idx.empty()) {
        cudaMemcpy(d_ai, A.row_idx.data(), A.row_idx.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
        cudaMemcpy(d_ax, A.vals.data(), A.vals.size() * sizeof(double), cudaMemcpyHostToDevice);
    }
    g3k_precompute_marginals<<<(m_a + 255) / 256, 256>>>(d_ap, d_ax, m_a, L, d_amarg);

    if (same_block) {
        d_bp = d_ap; d_bi = d_ai; d_bx = d_ax; d_bmarg = d_amarg;
    } else {
        gpuMallocChk(&d_bp, (size_t)(m_b + 1) * sizeof(int32_t));
        gpuMallocChk(&d_bi, std::max<size_t>(1, B.row_idx.size()) * sizeof(int32_t));
        gpuMallocChk(&d_bx, std::max<size_t>(1, B.vals.size()) * sizeof(double));
        gpuMallocChk(&d_bmarg, (size_t)m_b * P * sizeof(int32_t));
        cudaMemcpy(d_bp, B.col_ptr.data(), (size_t)(m_b + 1) * sizeof(int32_t), cudaMemcpyHostToDevice);
        if (!B.row_idx.empty()) {
            cudaMemcpy(d_bi, B.row_idx.data(), B.row_idx.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
            cudaMemcpy(d_bx, B.vals.data(), B.vals.size() * sizeof(double), cudaMemcpyHostToDevice);
        }
        g3k_precompute_marginals<<<(m_b + 255) / 256, 256>>>(d_bp, d_bx, m_b, L, d_bmarg);
    }

    int32_t *d_atp = nullptr, *d_atr = nullptr, *d_atgt = nullptr;
    double *d_atv = nullptr;
    int32_t *d_btp = nullptr, *d_btr = nullptr, *d_btgt = nullptr;
    double *d_btv = nullptr;
    if (has_tail) {
        gpuMallocChk(&d_atp, (size_t)(m_a + 1) * sizeof(int32_t));
        gpuMallocChk(&d_atr, std::max<size_t>(1, TA.row.size()) * sizeof(int32_t));
        gpuMallocChk(&d_atv, std::max<size_t>(1, TA.val.size()) * sizeof(double));
        gpuMallocChk(&d_atgt, std::max<size_t>(1, TA.gt.size()) * sizeof(int32_t));
        cudaMemcpy(d_atp, TA.ptr.data(), (size_t)(m_a + 1) * sizeof(int32_t), cudaMemcpyHostToDevice);
        if (!TA.row.empty()) {
            cudaMemcpy(d_atr, TA.row.data(), TA.row.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
            cudaMemcpy(d_atv, TA.val.data(), TA.val.size() * sizeof(double), cudaMemcpyHostToDevice);
            cudaMemcpy(d_atgt, TA.gt.data(), TA.gt.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
        }
        if (same_block) {
            d_btp = d_atp; d_btr = d_atr; d_btv = d_atv; d_btgt = d_atgt;
        } else {
            gpuMallocChk(&d_btp, (size_t)(m_b + 1) * sizeof(int32_t));
            gpuMallocChk(&d_btr, std::max<size_t>(1, TB.row.size()) * sizeof(int32_t));
            gpuMallocChk(&d_btv, std::max<size_t>(1, TB.val.size()) * sizeof(double));
            gpuMallocChk(&d_btgt, std::max<size_t>(1, TB.gt.size()) * sizeof(int32_t));
            cudaMemcpy(d_btp, TB.ptr.data(), (size_t)(m_b + 1) * sizeof(int32_t), cudaMemcpyHostToDevice);
            if (!TB.row.empty()) {
                cudaMemcpy(d_btr, TB.row.data(), TB.row.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
                cudaMemcpy(d_btv, TB.val.data(), TB.val.size() * sizeof(double), cudaMemcpyHostToDevice);
                cudaMemcpy(d_btgt, TB.gt.data(), TB.gt.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
            }
        }
    }

    int nc_max_pad = pad16(B_tile * P);
    int8_t *d_Ea = nullptr, *d_Eb = nullptr;
    int32_t *d_gram = nullptr, *d_scratch_i = nullptr;
    double *d_scratch_d = nullptr, *d_out = nullptr;
    gpuMallocChk(&d_Ea, std::max<size_t>(16, (size_t)F_pad * nc_max_pad));
    gpuMallocChk(&d_Eb, std::max<size_t>(16, (size_t)F_pad * nc_max_pad));
    gpuMallocChk(&d_gram, (size_t)nc_max_pad * nc_max_pad * sizeof(int32_t));
    gpuMallocChk(&d_out, (size_t)m_a * m_b * sizeof(double));

    int64_t num_slots = 65536;
    if (has_tail) {
        size_t per_slot = (size_t)3 * t_cap * sizeof(double) + (size_t)(t_cap + 1) * sizeof(int32_t);
        int64_t budget_slots = (int64_t)((256ULL * 1024 * 1024) / std::max<size_t>(1, per_slot));
        num_slots = std::max<int64_t>(256, std::min<int64_t>(65536, (budget_slots / 256) * 256));
        gpuMallocChk(&d_scratch_d, (size_t)num_slots * 3 * t_cap * sizeof(double));
        gpuMallocChk(&d_scratch_i, (size_t)num_slots * (t_cap + 1) * sizeof(int32_t));
    }

    cublasHandle_t handle = pc_cublas_handle();
    int32_t alpha = 1, beta = 0;

    int nb_a = (m_a + B_tile - 1) / B_tile;
    int nb_b = (m_b + B_tile - 1) / B_tile;
    for (int bi = 0; bi < nb_a; ++bi) {
        int ca0 = bi * B_tile, la = std::min(B_tile, m_a - ca0);
        int nca_pad = pad16(la * P);
        cudaMemset(d_Ea, 0, (size_t)F_pad * nca_pad);
        g3k_build_coretail_block<<<la, 256>>>(d_ap, d_ai, d_ax, ca0, la, F_pad, L, d_Ea);

        int bj_start = same_block ? bi : 0;
        for (int bj = bj_start; bj < nb_b; ++bj) {
            int cb0 = bj * B_tile, lb = std::min(B_tile, m_b - cb0);
            int ncb_pad = pad16(lb * P);
            const int8_t* ptr_B = d_Ea;
            if (!same_block || bj != bi) {
                cudaMemset(d_Eb, 0, (size_t)F_pad * ncb_pad);
                g3k_build_coretail_block<<<lb, 256>>>(d_bp, d_bi, d_bx, cb0, lb, F_pad, L, d_Eb);
                ptr_B = d_Eb;
            }
            cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N,
                         nca_pad, ncb_pad, F_pad,
                         &alpha, d_Ea, CUDA_R_8I, F_pad,
                         ptr_B, CUDA_R_8I, F_pad,
                         &beta, d_gram, CUDA_R_32I, nca_pad,
                         CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

            int blocks = (int)((num_slots + 255) / 256);
            g3k_coretail_finalize<<<blocks, 256>>>(
                d_gram, nca_pad, d_amarg, d_bmarg,
                d_ap, d_ai, d_ax, d_bp, d_bi, d_bx,
                d_atp, d_atr, d_atv, d_atgt,
                d_btp, d_btr, d_btv, d_btgt,
                ca0, la, cb0, lb, m_a, L, has_tail ? 1 : 0, same_block ? 1 : 0,
                t_cap, num_slots, inv_pairs, d_scratch_d, d_scratch_i, d_out);
            gpuErrchk(cudaPeekAtLastError());
        }
    }

    cudaMemcpy(result, d_out, (size_t)m_a * m_b * sizeof(double), cudaMemcpyDeviceToHost);

    if (d_scratch_d) cudaFree(d_scratch_d);
    if (d_scratch_i) cudaFree(d_scratch_i);
    if (d_atp) { cudaFree(d_atp); cudaFree(d_atr); cudaFree(d_atv); cudaFree(d_atgt); }
    if (!same_block && d_btp) { cudaFree(d_btp); cudaFree(d_btr); cudaFree(d_btv); cudaFree(d_btgt); }
    cudaFree(d_out); cudaFree(d_gram); cudaFree(d_Ea); cudaFree(d_Eb);
    cudaFree(d_ap); cudaFree(d_ai); cudaFree(d_ax); cudaFree(d_amarg);
    if (!same_block) { cudaFree(d_bp); cudaFree(d_bi); cudaFree(d_bx); cudaFree(d_bmarg); }
}

void run_tier2_intersection(const CleanCSC& A, const CleanCSC& B, bool same_block,
                            int n_genes, double* result) {
    int F = n_genes;
    int m_a = A.n_cells, m_b = B.n_cells;
    double inv_pairs = (F >= 2) ? (2.0 / ((double)F * (double)(F - 1))) : 0.0;

    TailCSC TA = build_tail_with_gt(A, 0.0);
    TailCSC TB = same_block ? TailCSC{} : build_tail_with_gt(B, 0.0);
    const TailCSC& TB_ref = same_block ? TA : TB;
    int m_cap = std::max(1, std::min(TA.max_tail_col, TB_ref.max_tail_col));

    int32_t *d_ap = nullptr, *d_ar = nullptr, *d_agt = nullptr;
    double *d_av = nullptr;
    int32_t *d_bp = nullptr, *d_br = nullptr, *d_bgt = nullptr;
    double *d_bv = nullptr;

    gpuMallocChk(&d_ap, (size_t)(m_a + 1) * sizeof(int32_t));
    gpuMallocChk(&d_ar, std::max<size_t>(1, TA.row.size()) * sizeof(int32_t));
    gpuMallocChk(&d_av, std::max<size_t>(1, TA.val.size()) * sizeof(double));
    gpuMallocChk(&d_agt, std::max<size_t>(1, TA.gt.size()) * sizeof(int32_t));
    cudaMemcpy(d_ap, TA.ptr.data(), (size_t)(m_a + 1) * sizeof(int32_t), cudaMemcpyHostToDevice);
    if (!TA.row.empty()) {
        cudaMemcpy(d_ar, TA.row.data(), TA.row.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
        cudaMemcpy(d_av, TA.val.data(), TA.val.size() * sizeof(double), cudaMemcpyHostToDevice);
        cudaMemcpy(d_agt, TA.gt.data(), TA.gt.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
    }

    if (same_block) {
        d_bp = d_ap; d_br = d_ar; d_bv = d_av; d_bgt = d_agt;
    } else {
        gpuMallocChk(&d_bp, (size_t)(m_b + 1) * sizeof(int32_t));
        gpuMallocChk(&d_br, std::max<size_t>(1, TB.row.size()) * sizeof(int32_t));
        gpuMallocChk(&d_bv, std::max<size_t>(1, TB.val.size()) * sizeof(double));
        gpuMallocChk(&d_bgt, std::max<size_t>(1, TB.gt.size()) * sizeof(int32_t));
        cudaMemcpy(d_bp, TB.ptr.data(), (size_t)(m_b + 1) * sizeof(int32_t), cudaMemcpyHostToDevice);
        if (!TB.row.empty()) {
            cudaMemcpy(d_br, TB.row.data(), TB.row.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
            cudaMemcpy(d_bv, TB.val.data(), TB.val.size() * sizeof(double), cudaMemcpyHostToDevice);
            cudaMemcpy(d_bgt, TB.gt.data(), TB.gt.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
        }
    }

    size_t per_slot = (size_t)3 * m_cap * sizeof(double) + (size_t)(m_cap + 1) * sizeof(int32_t);
    int64_t budget_slots = (int64_t)((512ULL * 1024 * 1024) / std::max<size_t>(1, per_slot));
    int64_t num_slots = std::max<int64_t>(256, std::min<int64_t>(65536, (budget_slots / 256) * 256));

    double *d_scratch_d = nullptr, *d_out = nullptr;
    int32_t* d_scratch_i = nullptr;
    gpuMallocChk(&d_scratch_d, (size_t)num_slots * 3 * m_cap * sizeof(double));
    gpuMallocChk(&d_scratch_i, (size_t)num_slots * (m_cap + 1) * sizeof(int32_t));
    gpuMallocChk(&d_out, (size_t)m_a * m_b * sizeof(double));

    int blocks = (int)((num_slots + 255) / 256);
    g3k_tier2_intersection_kernel<<<blocks, 256>>>(
        d_ap, d_ar, d_av, d_agt, d_bp, d_br, d_bv, d_bgt,
        m_a, m_b, same_block ? 1 : 0, m_cap, num_slots,
        inv_pairs, d_scratch_d, d_scratch_i, d_out);
    gpuErrchk(cudaPeekAtLastError());

    cudaMemcpy(result, d_out, (size_t)m_a * m_b * sizeof(double), cudaMemcpyDeviceToHost);

    cudaFree(d_out); cudaFree(d_scratch_d); cudaFree(d_scratch_i);
    cudaFree(d_ap); cudaFree(d_ar); cudaFree(d_av); cudaFree(d_agt);
    if (!same_block) { cudaFree(d_bp); cudaFree(d_br); cudaFree(d_bv); cudaFree(d_bgt); }
}

Gades3KendallProfile combine_profiles(const Gades3KendallProfile& a,
                                      const Gades3KendallProfile& b) {
    Gades3KendallProfile p;
    p.all_nonneg = a.all_nonneg && b.all_nonneg;
    p.all_int = a.all_int && b.all_int;
    p.max_val = std::max(a.max_val, b.max_val);
    if (!p.all_nonneg) { p.chosen_tier = -1; p.chosen_L = 0; return p; }
    if (p.all_int && p.max_val <= 1.0) { p.chosen_tier = 0; p.chosen_L = 1; return p; }
    if (p.all_int && a.chosen_tier <= 1 && b.chosen_tier <= 1) {
        p.chosen_tier = 1;
        p.chosen_L = std::max(a.chosen_L, b.chosen_L);
        if (p.chosen_L < 3) p.chosen_L = 7;
        return p;
    }
    p.chosen_tier = 2;
    p.chosen_L = 0;
    return p;
}

} // namespace

Gades3KendallProfile gades3_profile_csc_values(const double* x, int nnz) {
    Gades3KendallProfile p{true, true, 0.0, 0, 1};
    int64_t pos_cnt = 0, le3 = 0, le7 = 0, le15 = 0;
    for (int k = 0; k < nnz; ++k) {
        double v = x[k];
        if (!std::isfinite(v) || v < 0.0) {
            p.all_nonneg = false;
            p.all_int = false;
            p.chosen_tier = -1;
            p.chosen_L = 0;
            return p;
        }
        if (v == 0.0) continue;
        ++pos_cnt;
        if (v > p.max_val) p.max_val = v;
        if (p.all_int) {
            if (v > 1e7 || std::floor(v) != v) {
                p.all_int = false;
            } else {
                if (v <= 3.0) ++le3;
                if (v <= 7.0) ++le7;
                if (v <= 15.0) ++le15;
            }
        }
    }
    if (pos_cnt == 0 || (p.all_int && p.max_val <= 1.0)) {
        p.chosen_tier = 0; p.chosen_L = 1;
        return p;
    }
    if (p.all_int) {
        double f3 = (double)le3 / (double)pos_cnt;
        double f7 = (double)le7 / (double)pos_cnt;
        double f15 = (double)le15 / (double)pos_cnt;
        if (f3 >= 0.99) { p.chosen_tier = 1; p.chosen_L = 3; return p; }
        if (f7 >= 0.95) { p.chosen_tier = 1; p.chosen_L = 7; return p; }
        if (f15 >= 0.85) { p.chosen_tier = 1; p.chosen_L = 15; return p; }
    }
    p.chosen_tier = 2; p.chosen_L = 0;
    return p;
}

bool gades3_kendall_try_sparse_same(
    const int* csc_i, const int* csc_p, const double* csc_x,
    double* result, int n_genes, int n_cells, int nnz)
{
    if (gades3_disabled()) return false;
    if (n_cells <= 0) return true;
    if (n_genes < 2) {
        std::fill(result, result + (size_t)n_cells * n_cells, 0.0);
        return true;
    }
    Gades3KendallProfile prof = gades3_profile_csc_values(csc_x, nnz);
    if (!prof.all_nonneg) return false;

    PcKernelTimer _kt;
    CleanCSC A = filter_positive_csc(csc_i, csc_p, csc_x, n_genes, n_cells);
    if (prof.chosen_tier == 0) {
        run_tier0_binary(A, A, true, n_genes, result);
    } else if (prof.chosen_tier == 1) {
        run_tier1_coretail(A, A, true, n_genes, prof.chosen_L, result);
    } else {
        run_tier2_intersection(A, A, true, n_genes, result);
    }
    return true;
}

bool gades3_kendall_try_sparse_diff(
    const int* a_i, const int* a_p, const double* a_x,
    const int* b_i, const int* b_p, const double* b_x,
    double* result, int n_genes, int n_cells_a, int n_cells_b,
    int nnz_a, int nnz_b)
{
    if (gades3_disabled()) return false;
    if (n_cells_a <= 0 || n_cells_b <= 0) return true;
    if (n_genes < 2) {
        std::fill(result, result + (size_t)n_cells_a * n_cells_b, 0.0);
        return true;
    }
    Gades3KendallProfile pa = gades3_profile_csc_values(a_x, nnz_a);
    Gades3KendallProfile pb = gades3_profile_csc_values(b_x, nnz_b);
    Gades3KendallProfile prof = combine_profiles(pa, pb);
    if (!prof.all_nonneg) return false;

    PcKernelTimer _kt;
    CleanCSC A = filter_positive_csc(a_i, a_p, a_x, n_genes, n_cells_a);
    CleanCSC B = filter_positive_csc(b_i, b_p, b_x, n_genes, n_cells_b);
    if (prof.chosen_tier == 0) {
        run_tier0_binary(A, B, false, n_genes, result);
    } else if (prof.chosen_tier == 1) {
        run_tier1_coretail(A, B, false, n_genes, prof.chosen_L, result);
    } else {
        run_tier2_intersection(A, B, false, n_genes, result);
    }
    return true;
}
