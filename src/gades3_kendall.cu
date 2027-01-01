#include "gades3_kendall.cuh"
#include "gades3_common.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

struct TailCSC {
    std::vector<int32_t> ptr;
    std::vector<int32_t> row;
    std::vector<double> val;
    std::vector<int32_t> gt;
    int max_tail_col = 0;
};

// Extract entries > threshold (threshold = 0 for Tier 2 all-positive, or L for Tier 1 tail)
// and compute per-cell gt[k] = |{h in same extracted column : val[h] > val[k]}|.
TailCSC build_tail_with_gt(const G3CanonCSC& csc, double threshold) {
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
    int32_t diag_tile, double inv_pairs,
    double* tile_out)
{
    int li = blockIdx.x * blockDim.x + threadIdx.x;
    int lj = blockIdx.y * blockDim.y + threadIdx.y;
    if (li >= la || lj >= lb) return;
    if (diag_tile && li > lj) return;
    int a = ca0 + li, b = cb0 + lj;
    double val = 0.0;
    if (!diag_tile || li != lj) {
        int64_t m = (int64_t)gram[(int64_t)lj * ld_gram + li];
        int64_t disc = ((int64_t)nnz_a[a] - m) * ((int64_t)nnz_b[b] - m);
        val = (double)disc * inv_pairs;
    }
    tile_out[(int64_t)lj * la + li] = val;
    if (diag_tile && li != lj) {
        tile_out[(int64_t)li * la + lj] = val;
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
    int32_t L, int32_t has_tail, int32_t diag_tile,
    int32_t t_cap, int64_t num_slots, double inv_pairs,
    double* scratch_d, int32_t* scratch_i, double* tile_out)
{
    int64_t slot = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t n_tasks = diag_tile ? ((int64_t)la * (la - 1) / 2) : ((int64_t)la * lb);
    int P = L + 1;

    double* buf1 = has_tail ? (scratch_d + slot * (3LL * t_cap)) : nullptr;
    double* buf2 = has_tail ? (buf1 + t_cap) : nullptr;
    double* buf3 = has_tail ? (buf2 + t_cap) : nullptr;
    int32_t* bit = has_tail ? (scratch_i + slot * (int64_t)(t_cap + 1)) : nullptr;

    if (diag_tile) {
        for (int64_t d = slot; d < la; d += num_slots) {
            tile_out[d * la + d] = 0.0;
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
                    int pos = g3_gallop_find(b_row, ib_lo, ib_hi, at_row[ia]);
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
                    int pos = g3_gallop_find(a_row, ia_lo, ia_hi, bt_row[ib]);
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
        tile_out[(int64_t)lj * la + li] = val;
        if (diag_tile) {
            tile_out[(int64_t)li * la + lj] = val;
        }
    }
}

// ─── Tier 2: Intersection-Only exact Kendall (non-negative floats / wide ints) ───

__global__ void g3k_tier2_intersection_kernel(
    const int32_t* a_ptr, const int32_t* a_row, const double* a_val, const int32_t* a_gt,
    const int32_t* b_ptr, const int32_t* b_row, const double* b_val, const int32_t* b_gt,
    int32_t ca0, int32_t la, int32_t cb0, int32_t lb,
    int32_t diag_tile, int32_t m_cap, int64_t num_slots,
    double inv_pairs, double* scratch_d, int32_t* scratch_i, double* tile_out)
{
    int64_t slot = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t n_tasks = diag_tile ? ((int64_t)la * (la - 1) / 2) : ((int64_t)la * lb);
    double* va = scratch_d + slot * (3LL * m_cap);
    double* vb = va + m_cap;
    double* ub = vb + m_cap;
    int32_t* bit = scratch_i + slot * (int64_t)(m_cap + 1);

    if (diag_tile) {
        for (int64_t d = slot; d < la; d += num_slots) {
            tile_out[d * la + d] = 0.0;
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

        int ia = a_ptr[a], ea = a_ptr[a + 1];
        int ib = b_ptr[b], eb = b_ptr[b + 1];
        int na = ea - ia, nb = eb - ib;
        int m = 0;
        int64_t sum_gt = 0;

        if (na > 0 && nb > 0) {
            if (na <= nb && (nb > 4 * na)) {
                int lo = ib;
                for (int p = ia; p < ea; ++p) {
                    int pos = g3_gallop_find(b_row, lo, eb, a_row[p]);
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
                    int pos = g3_gallop_find(a_row, lo, ea, b_row[p]);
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
        tile_out[(int64_t)lj * la + li] = val;
        if (diag_tile) {
            tile_out[(int64_t)li * la + lj] = val;
        }
    }
}

// ─── RAII upload structs & Host drivers ───

struct DevKendallCSC {
    G3DeviceBuf<int32_t> ptr, row, nnz, marg;
    G3DeviceBuf<double> val;

    void upload_binary(const G3CanonCSC& c) {
        ptr.upload(c.col_ptr);
        row.upload(c.row_idx);
        nnz.upload(c.nnz_col);
    }

    void upload_coretail(const G3CanonCSC& c, int L) {
        ptr.upload(c.col_ptr);
        row.upload(c.row_idx);
        val.upload(c.vals);
        marg.alloc((size_t)c.n_cells * (L + 1));
        g3k_precompute_marginals<<<(c.n_cells + 255) / 256, 256>>>(
            ptr.data(), val.data(), c.n_cells, L, marg.data());
        gpuErrchk(cudaPeekAtLastError());
    }
};

struct DevTailCSC {
    G3DeviceBuf<int32_t> ptr, row, gt;
    G3DeviceBuf<double> val;

    void upload(const TailCSC& t) {
        ptr.upload(t.ptr);
        row.upload(t.row);
        val.upload(t.val);
        gt.upload(t.gt);
    }
};

bool run_tier0_binary(const G3CanonCSC& A, const G3CanonCSC& B, bool same_block,
                      int n_genes, double* result) {
    int F_pad = g3_pad16(n_genes);
    int m_a = A.n_cells, m_b = B.n_cells;
    double inv_pairs = (n_genes >= 2) ? (2.0 / ((double)n_genes * (double)(n_genes - 1))) : 0.0;

    int max_b = (F_pad > 0) ? (int)((256ULL * 1024 * 1024) / (2ULL * F_pad)) : 4096;
    int B_tile = std::min(4096, std::max(64, (max_b / 16) * 16));
    B_tile = std::max(16, std::min(B_tile, g3_pad16(std::max(m_a, m_b))));

    DevKendallCSC dA, dB;
    dA.upload_binary(A);
    if (!same_block) dB.upload_binary(B);
    const DevKendallCSC& dB_ref = same_block ? dA : dB;

    G3DeviceBuf<int8_t> d_Ba, d_Bb;
    G3DeviceBuf<int32_t> d_gram;
    G3DeviceBuf<double> d_tile;
    d_Ba.alloc(std::max<size_t>(16, (size_t)F_pad * B_tile));
    d_Bb.alloc(std::max<size_t>(16, (size_t)F_pad * B_tile));
    d_gram.alloc((size_t)B_tile * B_tile);
    d_tile.alloc((size_t)B_tile * B_tile);
    std::vector<double> h_tile((size_t)B_tile * B_tile);

    cublasHandle_t handle = pc_cublas_handle();
    int nb_a = (m_a + B_tile - 1) / B_tile;
    int nb_b = (m_b + B_tile - 1) / B_tile;

    for (int bi = 0; bi < nb_a; ++bi) {
        int ca0 = bi * B_tile, la = std::min(B_tile, m_a - ca0);
        int la_pad = g3_pad16(la);
        d_Ba.zero((size_t)F_pad * la_pad);
        g3k_build_binary_block<<<la, 256>>>(dA.ptr.data(), dA.row.data(), ca0, la, F_pad, d_Ba.data());

        for (int bj = (same_block ? bi : 0); bj < nb_b; ++bj) {
            int cb0 = bj * B_tile, lb = std::min(B_tile, m_b - cb0);
            int lb_pad = g3_pad16(lb);
            bool diag_tile = (same_block && bi == bj);
            const int8_t* ptr_B = d_Ba.data();
            if (!diag_tile) {
                d_Bb.zero((size_t)F_pad * lb_pad);
                g3k_build_binary_block<<<lb, 256>>>(dB_ref.ptr.data(), dB_ref.row.data(), cb0, lb, F_pad, d_Bb.data());
                ptr_B = d_Bb.data();
            }
            if (!g3_gemm_i8(handle, la_pad, lb_pad, F_pad, d_Ba.data(), ptr_B, d_gram.data(), 0))
                return false;

            dim3 blk(16, 16), grd((la + 15) / 16, (lb + 15) / 16);
            g3k_binary_finalize<<<grd, blk>>>(
                d_gram.data(), la_pad, dA.nnz.data(), dB_ref.nnz.data(),
                ca0, la, cb0, lb, diag_tile ? 1 : 0, inv_pairs, d_tile.data());
            gpuErrchk(cudaPeekAtLastError());

            d_tile.download(h_tile.data(), (size_t)la * lb);
            g3_scatter_tile_to_host(h_tile.data(), ca0, la, cb0, lb, m_a, same_block, result);
        }
    }
    return true;
}

bool run_tier1_coretail(const G3CanonCSC& A, const G3CanonCSC& B, bool same_block,
                        int n_genes, int L, double* result) {
    int F_pad = g3_pad16(n_genes), P = L + 1;
    int m_a = A.n_cells, m_b = B.n_cells;
    double inv_pairs = (n_genes >= 2) ? (2.0 / ((double)n_genes * (double)(n_genes - 1))) : 0.0;

    TailCSC TA = build_tail_with_gt(A, (double)L);
    TailCSC TB = same_block ? TailCSC{} : build_tail_with_gt(B, (double)L);
    const TailCSC& TB_ref = same_block ? TA : TB;
    bool has_tail = (!TA.row.empty() || !TB_ref.row.empty());
    int t_cap = std::max(1, std::max(TA.max_tail_col, TB_ref.max_tail_col));

    int max_b_f = (F_pad > 0) ? (int)((256ULL * 1024 * 1024) / (2ULL * F_pad * P)) : 512;
    int max_b_g = 8192 / P;
    int B_tile = std::max(16, (std::min(std::min(max_b_f, max_b_g), std::max(m_a, m_b)) / 16) * 16);

    DevKendallCSC dA, dB;
    dA.upload_coretail(A, L);
    if (!same_block) dB.upload_coretail(B, L);
    const DevKendallCSC& dB_ref = same_block ? dA : dB;

    DevTailCSC dTA, dTB;
    if (has_tail) {
        dTA.upload(TA);
        if (!same_block) dTB.upload(TB);
    }
    const DevTailCSC& dTB_ref = same_block ? dTA : dTB;

    int nc_max_pad = g3_pad16(B_tile * P);
    G3DeviceBuf<int8_t> d_Ea, d_Eb;
    G3DeviceBuf<int32_t> d_gram, d_scratch_i;
    G3DeviceBuf<double> d_scratch_d, d_tile;
    d_Ea.alloc(std::max<size_t>(16, (size_t)F_pad * nc_max_pad));
    d_Eb.alloc(std::max<size_t>(16, (size_t)F_pad * nc_max_pad));
    d_gram.alloc((size_t)nc_max_pad * nc_max_pad);
    d_tile.alloc((size_t)B_tile * B_tile);
    std::vector<double> h_tile((size_t)B_tile * B_tile);

    int64_t num_slots = 65536;
    if (has_tail) {
        size_t per_slot = (size_t)3 * t_cap * sizeof(double) + (size_t)(t_cap + 1) * sizeof(int32_t);
        int64_t budget = (int64_t)((256ULL * 1024 * 1024) / std::max<size_t>(1, per_slot));
        num_slots = std::max<int64_t>(256, std::min<int64_t>(65536, (budget / 256) * 256));
        d_scratch_d.alloc((size_t)num_slots * 3 * t_cap);
        d_scratch_i.alloc((size_t)num_slots * (t_cap + 1));
    }

    cublasHandle_t handle = pc_cublas_handle();
    int nb_a = (m_a + B_tile - 1) / B_tile;
    int nb_b = (m_b + B_tile - 1) / B_tile;

    for (int bi = 0; bi < nb_a; ++bi) {
        int ca0 = bi * B_tile, la = std::min(B_tile, m_a - ca0);
        int nca_pad = g3_pad16(la * P);
        d_Ea.zero((size_t)F_pad * nca_pad);
        g3k_build_coretail_block<<<la, 256>>>(dA.ptr.data(), dA.row.data(), dA.val.data(), ca0, la, F_pad, L, d_Ea.data());

        for (int bj = (same_block ? bi : 0); bj < nb_b; ++bj) {
            int cb0 = bj * B_tile, lb = std::min(B_tile, m_b - cb0);
            int ncb_pad = g3_pad16(lb * P);
            bool diag_tile = (same_block && bi == bj);
            const int8_t* ptr_B = d_Ea.data();
            if (!diag_tile) {
                d_Eb.zero((size_t)F_pad * ncb_pad);
                g3k_build_coretail_block<<<lb, 256>>>(dB_ref.ptr.data(), dB_ref.row.data(), dB_ref.val.data(), cb0, lb, F_pad, L, d_Eb.data());
                ptr_B = d_Eb.data();
            }
            if (!g3_gemm_i8(handle, nca_pad, ncb_pad, F_pad, d_Ea.data(), ptr_B, d_gram.data(), 0))
                return false;

            int blocks = (int)((num_slots + 255) / 256);
            g3k_coretail_finalize<<<blocks, 256>>>(
                d_gram.data(), nca_pad, dA.marg.data(), dB_ref.marg.data(),
                dA.ptr.data(), dA.row.data(), dA.val.data(),
                dB_ref.ptr.data(), dB_ref.row.data(), dB_ref.val.data(),
                dTA.ptr.data(), dTA.row.data(), dTA.val.data(), dTA.gt.data(),
                dTB_ref.ptr.data(), dTB_ref.row.data(), dTB_ref.val.data(), dTB_ref.gt.data(),
                ca0, la, cb0, lb, L, has_tail ? 1 : 0, diag_tile ? 1 : 0,
                t_cap, num_slots, inv_pairs, d_scratch_d.data(), d_scratch_i.data(), d_tile.data());
            gpuErrchk(cudaPeekAtLastError());

            d_tile.download(h_tile.data(), (size_t)la * lb);
            g3_scatter_tile_to_host(h_tile.data(), ca0, la, cb0, lb, m_a, same_block, result);
        }
    }
    return true;
}

void run_tier2_intersection(const G3CanonCSC& A, const G3CanonCSC& B, bool same_block,
                            int n_genes, double* result) {
    int m_a = A.n_cells, m_b = B.n_cells;
    double inv_pairs = (n_genes >= 2) ? (2.0 / ((double)n_genes * (double)(n_genes - 1))) : 0.0;

    TailCSC TA = build_tail_with_gt(A, 0.0);
    TailCSC TB = same_block ? TailCSC{} : build_tail_with_gt(B, 0.0);
    const TailCSC& TB_ref = same_block ? TA : TB;
    int m_cap = std::max(1, std::min(TA.max_tail_col, TB_ref.max_tail_col));
    int B_tile = std::min(4096, std::max(m_a, m_b));

    DevTailCSC dTA, dTB;
    dTA.upload(TA);
    if (!same_block) dTB.upload(TB);
    const DevTailCSC& dTB_ref = same_block ? dTA : dTB;

    size_t per_slot = (size_t)3 * m_cap * sizeof(double) + (size_t)(m_cap + 1) * sizeof(int32_t);
    int64_t budget = (int64_t)((512ULL * 1024 * 1024) / std::max<size_t>(1, per_slot));
    int64_t num_slots = std::max<int64_t>(256, std::min<int64_t>(65536, (budget / 256) * 256));

    G3DeviceBuf<double> d_scratch_d, d_tile;
    G3DeviceBuf<int32_t> d_scratch_i;
    d_scratch_d.alloc((size_t)num_slots * 3 * m_cap);
    d_scratch_i.alloc((size_t)num_slots * (m_cap + 1));
    d_tile.alloc((size_t)B_tile * B_tile);
    std::vector<double> h_tile((size_t)B_tile * B_tile);

    int blocks = (int)((num_slots + 255) / 256);
    int nb_a = (m_a + B_tile - 1) / B_tile;
    int nb_b = (m_b + B_tile - 1) / B_tile;
    for (int bi = 0; bi < nb_a; ++bi) {
        int ca0 = bi * B_tile, la = std::min(B_tile, m_a - ca0);
        for (int bj = (same_block ? bi : 0); bj < nb_b; ++bj) {
            int cb0 = bj * B_tile, lb = std::min(B_tile, m_b - cb0);
            bool diag_tile = (same_block && bi == bj);
            g3k_tier2_intersection_kernel<<<blocks, 256>>>(
                dTA.ptr.data(), dTA.row.data(), dTA.val.data(), dTA.gt.data(),
                dTB_ref.ptr.data(), dTB_ref.row.data(), dTB_ref.val.data(), dTB_ref.gt.data(),
                ca0, la, cb0, lb, diag_tile ? 1 : 0, m_cap, num_slots,
                inv_pairs, d_scratch_d.data(), d_scratch_i.data(), d_tile.data());
            gpuErrchk(cudaPeekAtLastError());

            d_tile.download(h_tile.data(), (size_t)la * lb);
            g3_scatter_tile_to_host(h_tile.data(), ca0, la, cb0, lb, m_a, same_block, result);
        }
    }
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
        p.chosen_L = std::max(3, std::max(a.chosen_L, b.chosen_L));
        return p;
    }
    p.chosen_tier = 2;
    p.chosen_L = 0;
    return p;
}

void dispatch_kendall_tiers(const G3CanonCSC& A, const G3CanonCSC& B, bool same_block,
                            const Gades3KendallProfile& prof, int n_genes, double* result) {
    if (prof.chosen_tier == 0 && run_tier0_binary(A, B, same_block, n_genes, result)) return;
    if (prof.chosen_tier == 1 && run_tier1_coretail(A, B, same_block, n_genes, prof.chosen_L, result)) return;
    run_tier2_intersection(A, B, same_block, n_genes, result);
}

} // namespace

Gades3KendallProfile gades3_profile_csc_values(const double* x, int nnz) {
    Gades3KendallProfile p{true, true, 0.0, 0, 1};
    int64_t pos_cnt = 0, le3 = 0, le7 = 0, le15 = 0;
    for (int k = 0; k < nnz; ++k) {
        double v = x[k];
        if (!std::isfinite(v) || v < 0.0) {
            p.all_nonneg = false; p.all_int = false; p.chosen_tier = -1; p.chosen_L = 0;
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
    if (pos_cnt == 0 || (p.all_int && p.max_val <= 1.0)) { p.chosen_tier = 0; p.chosen_L = 1; return p; }
    if (p.all_int) {
        if ((double)le3 / pos_cnt >= 0.99) { p.chosen_tier = 1; p.chosen_L = 3; return p; }
        if ((double)le7 / pos_cnt >= 0.95) { p.chosen_tier = 1; p.chosen_L = 7; return p; }
        if ((double)le15 / pos_cnt >= 0.85) { p.chosen_tier = 1; p.chosen_L = 15; return p; }
    }
    p.chosen_tier = 2; p.chosen_L = 0;
    return p;
}

bool gades3_kendall_try_sparse_same(
    const int* csc_i, const int* csc_p, const double* csc_x,
    double* result, int n_genes, int n_cells, int nnz)
{
    if (g3_disabled()) return false;
    if (n_cells <= 0) return true;
    if (n_genes < 2) { std::fill(result, result + (size_t)n_cells * n_cells, 0.0); return true; }
    Gades3KendallProfile prof = gades3_profile_csc_values(csc_x, nnz);
    // Only dispatch discrete Tier 0 (binary) and Tier 1 (Core-Tail integer) here;
    // continuous floats (Tier 2) stay on GADES 2.0's shared-memory warp PCP kernel
    // which beats global-memory intersection on Smart-seq2 (e.g. HLCA_lung).
    if (!prof.all_nonneg || prof.chosen_tier > 1) return false;

    PcKernelTimer _kt;
    G3CanonCSC A = g3_canonicalize_csc(csc_i, csc_p, csc_x, n_genes, n_cells, true);
    if (A.had_duplicates) {
        prof = gades3_profile_csc_values(A.vals.data(), (int)A.vals.size());
        if (!prof.all_nonneg || prof.chosen_tier > 1) return false;
    }
    dispatch_kendall_tiers(A, A, true, prof, n_genes, result);
    return true;
}

bool gades3_kendall_try_sparse_diff(
    const int* a_i, const int* a_p, const double* a_x,
    const int* b_i, const int* b_p, const double* b_x,
    double* result, int n_genes, int n_cells_a, int n_cells_b,
    int nnz_a, int nnz_b)
{
    if (g3_disabled()) return false;
    if (n_cells_a <= 0 || n_cells_b <= 0) return true;
    if (n_genes < 2) { std::fill(result, result + (size_t)n_cells_a * n_cells_b, 0.0); return true; }
    Gades3KendallProfile pa = gades3_profile_csc_values(a_x, nnz_a);
    Gades3KendallProfile pb = gades3_profile_csc_values(b_x, nnz_b);
    Gades3KendallProfile prof = combine_profiles(pa, pb);
    if (!prof.all_nonneg || prof.chosen_tier > 1) return false;

    PcKernelTimer _kt;
    G3CanonCSC A = g3_canonicalize_csc(a_i, a_p, a_x, n_genes, n_cells_a, true);
    G3CanonCSC B = g3_canonicalize_csc(b_i, b_p, b_x, n_genes, n_cells_b, true);
    if (A.had_duplicates || B.had_duplicates) {
        if (A.had_duplicates) pa = gades3_profile_csc_values(A.vals.data(), (int)A.vals.size());
        if (B.had_duplicates) pb = gades3_profile_csc_values(B.vals.data(), (int)B.vals.size());
        prof = combine_profiles(pa, pb);
        if (!prof.all_nonneg || prof.chosen_tier > 1) return false;
    }
    dispatch_kendall_tiers(A, B, false, prof, n_genes, result);
    return true;
}
