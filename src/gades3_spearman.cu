#include "gades3_spearman.cuh"
#include "gades3_common.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

inline bool g3s_use_tf32() {
    const char* e = std::getenv("GADES_SPEARMAN_TF32");
    return e && e[0] && e[0] != '0';
}

struct ShiftedRanks {
    std::vector<float> v;
    std::vector<double> zr;
    std::vector<double> nsq;
};

ShiftedRanks compute_shifted_ranks(const G3CanonCSC& csc) {
    int n_genes = csc.n_genes, n_cells = csc.n_cells;
    ShiftedRanks r;
    r.v.resize(csc.vals.size());
    r.zr.resize(n_cells);
    r.nsq.resize(n_cells);
    double mean_rank = (double)(n_genes + 1) * 0.5;

    #pragma omp parallel for schedule(dynamic, 32)
    for (int c = 0; c < n_cells; ++c) {
        int start = csc.col_ptr[c], end = csc.col_ptr[c + 1];
        int nnz = end - start;
        std::vector<std::pair<double, int>> entries(nnz);
        for (int k = 0; k < nnz; ++k) entries[k] = {csc.vals[start + k], k};
        std::sort(entries.begin(), entries.end());

        int neg_cnt = 0, exp_zero = 0;
        for (int k = 0; k < nnz; ++k) {
            if (entries[k].first < 0.0) ++neg_cnt;
            else if (entries[k].first == 0.0) ++exp_zero;
        }
        int tot_zeros = (n_genes - nnz) + exp_zero;
        double zr = (tot_zeros > 0)
            ? ((double)(neg_cnt + 1 + neg_cnt + tot_zeros) * 0.5 - mean_rank) : 0.0;
        r.zr[c] = zr;

        double active_sq = 0.0;
        auto fill_range = [&](int lo, int hi, int gpos_start) {
            int i = lo, gpos = gpos_start;
            while (i < hi) {
                int eq = i + 1;
                while (eq < hi && entries[eq].first == entries[i].first) ++eq;
                double rk = (double)(gpos + 1 + gpos + (eq - i)) * 0.5 - mean_rank;
                float vshift = (float)(rk - zr);
                for (int k = i; k < eq; ++k) {
                    r.v[start + entries[k].second] = vshift;
                    active_sq += rk * rk;
                }
                gpos += (eq - i);
                i = eq;
            }
        };
        fill_range(0, neg_cnt, 0);
        for (int k = neg_cnt; k < neg_cnt + exp_zero; ++k) {
            r.v[start + entries[k].second] = 0.0f;
            active_sq += zr * zr;
        }
        fill_range(neg_cnt + exp_zero, nnz, neg_cnt + tot_zeros);
        r.nsq[c] = active_sq + (double)(n_genes - nnz) * zr * zr;
    }
    return r;
}

__global__ void g3s_scatter_v_block(
    const int32_t* col_ptr, const int32_t* row_idx, const float* v_vals,
    int32_t c0, int32_t len, int32_t n_genes, float* V_colmajor)
{
    int lc = blockIdx.x;
    if (lc >= len) return;
    int c = c0 + lc;
    int s = col_ptr[c], e = col_ptr[c + 1];
    int64_t base = (int64_t)lc * n_genes;
    for (int i = s + threadIdx.x; i < e; i += blockDim.x) {
        V_colmajor[base + row_idx[i]] = v_vals[i];
    }
}

__global__ void g3s_finalize_tile(
    const float* gram, int32_t ld_gram,
    const double* zr_a, const double* nsq_a,
    const double* zr_b, const double* nsq_b,
    int32_t ca0, int32_t la, int32_t cb0, int32_t lb,
    int32_t n_genes, int32_t diag_tile, double* tile_out)
{
    int li = blockIdx.x * blockDim.x + threadIdx.x;
    int lj = blockIdx.y * blockDim.y + threadIdx.y;
    if (li >= la || lj >= lb) return;
    if (diag_tile && li > lj) return;
    int a = ca0 + li, b = cb0 + lj;

    double dist = 0.0;
    if (!diag_tile || li != lj) {
        double dot_v = (double)gram[(int64_t)lj * ld_gram + li];
        double dot = dot_v - (double)n_genes * zr_a[a] * zr_b[b];
        dist = 1.0 - dot / sqrt(nsq_a[a] * nsq_b[b]);
    }
    tile_out[(int64_t)lj * la + li] = dist;
    if (diag_tile && li != lj) tile_out[(int64_t)li * la + lj] = dist;
}

struct DevSpearmanBlock {
    G3DeviceBuf<int32_t> ptr, row;
    G3DeviceBuf<float> v;
    G3DeviceBuf<double> zr, nsq;
    void upload(const G3CanonCSC& c, const ShiftedRanks& r) {
        ptr.upload(c.col_ptr); row.upload(c.row_idx);
        v.upload(r.v); zr.upload(r.zr); nsq.upload(r.nsq);
    }
};

bool run_spearman_gemm(const G3CanonCSC& A, const G3CanonCSC& B,
                       bool same_block, double* result) {
    int n_genes = A.n_genes, m_a = A.n_cells, m_b = B.n_cells;
    ShiftedRanks ra = compute_shifted_ranks(A);
    ShiftedRanks rb = same_block ? ShiftedRanks{} : compute_shifted_ranks(B);

    int max_b = (n_genes > 0) ? (int)((256ULL * 1024 * 1024) / (8ULL * n_genes)) : 4096;
    int B_tile = std::max(1, std::min(std::min(4096, std::max(32, max_b)), std::max(m_a, m_b)));

    DevSpearmanBlock dA, dB;
    dA.upload(A, ra);
    if (!same_block) dB.upload(B, rb);
    const DevSpearmanBlock& dB_ref = same_block ? dA : dB;

    G3DeviceBuf<float> d_Va, d_Vb, d_gram;
    G3DeviceBuf<double> d_tile;
    d_Va.alloc((size_t)n_genes * B_tile);
    d_Vb.alloc((size_t)n_genes * B_tile);
    d_gram.alloc((size_t)B_tile * B_tile);
    d_tile.alloc((size_t)B_tile * B_tile);
    std::vector<double> h_tile((size_t)B_tile * B_tile);

    cublasHandle_t handle = g3s_use_tf32() ? pc_cublas_handle_tf32() : pc_cublas_handle();
    const float alpha = 1.0f, beta = 0.0f;

    int nb_a = (m_a + B_tile - 1) / B_tile;
    int nb_b = (m_b + B_tile - 1) / B_tile;
    for (int bi = 0; bi < nb_a; ++bi) {
        int ca0 = bi * B_tile, la = std::min(B_tile, m_a - ca0);
        d_Va.zero((size_t)n_genes * la);
        g3s_scatter_v_block<<<la, 256>>>(dA.ptr.data(), dA.row.data(), dA.v.data(), ca0, la, n_genes, d_Va.data());

        for (int bj = (same_block ? bi : 0); bj < nb_b; ++bj) {
            int cb0 = bj * B_tile, lb = std::min(B_tile, m_b - cb0);
            bool diag_tile = (same_block && bi == bj);
            const float* ptr_B = d_Va.data();
            if (!diag_tile) {
                d_Vb.zero((size_t)n_genes * lb);
                g3s_scatter_v_block<<<lb, 256>>>(dB_ref.ptr.data(), dB_ref.row.data(), dB_ref.v.data(), cb0, lb, n_genes, d_Vb.data());
                ptr_B = d_Vb.data();
            }
            cublasStatus_t st = cublasSgemm(
                handle, CUBLAS_OP_T, CUBLAS_OP_N, la, lb, n_genes,
                &alpha, d_Va.data(), n_genes, ptr_B, n_genes,
                &beta, d_gram.data(), la);
            if (st != CUBLAS_STATUS_SUCCESS) return false;

            dim3 blk(16, 16), grd((la + 15) / 16, (lb + 15) / 16);
            g3s_finalize_tile<<<grd, blk>>>(
                d_gram.data(), la, dA.zr.data(), dA.nsq.data(),
                dB_ref.zr.data(), dB_ref.nsq.data(),
                ca0, la, cb0, lb, n_genes, diag_tile ? 1 : 0, d_tile.data());
            gpuErrchk(cudaPeekAtLastError());

            d_tile.download(h_tile.data(), (size_t)la * lb);
            g3_scatter_tile_to_host(h_tile.data(), ca0, la, cb0, lb, m_a, same_block, result);
        }
    }
    return true;
}

} // namespace

bool gades3_spearman_try_sparse_same(
    const int* csc_i, const int* csc_p, const double* csc_x,
    double* result, int n_genes, int n_cells, int /*nnz*/)
{
    if (g3_disabled()) return false;
    if (n_cells <= 0) return true;
    PcKernelTimer _kt;
    G3CanonCSC A = g3_canonicalize_csc(csc_i, csc_p, csc_x, n_genes, n_cells, false);
    return run_spearman_gemm(A, A, true, result);
}

bool gades3_spearman_try_sparse_diff(
    const int* a_i, const int* a_p, const double* a_x,
    const int* b_i, const int* b_p, const double* b_x,
    double* result, int n_genes, int n_cells_a, int n_cells_b,
    int /*nnz_a*/, int /*nnz_b*/)
{
    if (g3_disabled()) return false;
    if (n_cells_a <= 0 || n_cells_b <= 0) return true;
    PcKernelTimer _kt;
    G3CanonCSC A = g3_canonicalize_csc(a_i, a_p, a_x, n_genes, n_cells_a, false);
    G3CanonCSC B = g3_canonicalize_csc(b_i, b_p, b_x, n_genes, n_cells_b, false);
    return run_spearman_gemm(A, B, false, result);
}
