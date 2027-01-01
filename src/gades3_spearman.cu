#include "gades3_spearman.cuh"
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

inline bool g3s_disabled() {
    const char* e = std::getenv("GADES_DISABLE_GADES3");
    return e && e[0] && e[0] != '0';
}

inline bool g3s_use_tf32() {
    const char* e = std::getenv("GADES_SPEARMAN_TF32");
    return e && e[0] && e[0] != '0';
}

void spearman_shifted_ranks_omp(
    const int* csc_p, const double* csc_x, int n_genes, int n_cells,
    std::vector<float>& v_out, std::vector<double>& zr_out, std::vector<double>& nsq_out)
{
    double mean_rank = (double)(n_genes + 1) * 0.5;
    #pragma omp parallel for schedule(dynamic, 32)
    for (int c = 0; c < n_cells; ++c) {
        int start = csc_p[c];
        int end = csc_p[c + 1];
        int nnz = end - start;

        std::vector<std::pair<double, int>> entries(nnz);
        for (int k = 0; k < nnz; ++k) {
            entries[k] = {csc_x[start + k], k};
        }
        std::sort(entries.begin(), entries.end());

        int neg_count = 0, exp_zero = 0;
        for (int k = 0; k < nnz; ++k) {
            if (entries[k].first < 0.0) ++neg_count;
            else if (entries[k].first == 0.0) ++exp_zero;
        }
        int total_zeros = (n_genes - nnz) + exp_zero;
        double zr = (total_zeros > 0)
            ? ((double)(neg_count + 1 + neg_count + total_zeros) * 0.5 - mean_rank)
            : 0.0;
        zr_out[c] = zr;

        double active_sq = 0.0;
        int i = 0, gpos = 0;
        while (i < neg_count) {
            int eq = i + 1;
            while (eq < neg_count && entries[eq].first == entries[i].first) ++eq;
            double rk = (double)(gpos + 1 + gpos + (eq - i)) * 0.5 - mean_rank;
            float vshift = (float)(rk - zr);
            for (int k = i; k < eq; ++k) {
                v_out[start + entries[k].second] = vshift;
                active_sq += rk * rk;
            }
            gpos += (eq - i);
            i = eq;
        }
        for (int k = neg_count; k < neg_count + exp_zero; ++k) {
            v_out[start + entries[k].second] = 0.0f;
            active_sq += zr * zr;
        }
        gpos = neg_count + total_zeros;
        i = neg_count + exp_zero;
        while (i < nnz) {
            int eq = i + 1;
            while (eq < nnz && entries[eq].first == entries[i].first) ++eq;
            double rk = (double)(gpos + 1 + gpos + (eq - i)) * 0.5 - mean_rank;
            float vshift = (float)(rk - zr);
            for (int k = i; k < eq; ++k) {
                v_out[start + entries[k].second] = vshift;
                active_sq += rk * rk;
            }
            gpos += (eq - i);
            i = eq;
        }
        int imp_zeros = n_genes - nnz;
        nsq_out[c] = active_sq + (double)imp_zeros * zr * zr;
    }
}

__global__ void g3s_scatter_v_block(
    const int32_t* col_ptr, const int32_t* row_idx, const float* v_vals,
    int32_t c_start, int32_t c_len, int32_t n_genes, float* V_colmajor)
{
    int lc = blockIdx.x;
    if (lc >= c_len) return;
    int c = c_start + lc;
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
    int32_t m_a, int32_t n_genes, int32_t same_block,
    double* out_colmajor)
{
    int li = blockIdx.x * blockDim.x + threadIdx.x;
    int lj = blockIdx.y * blockDim.y + threadIdx.y;
    if (li >= la || lj >= lb) return;
    int a = ca0 + li, b = cb0 + lj;
    if (same_block && a > b) return;

    double dist = 0.0;
    if (!same_block || a != b) {
        double dot_v = (double)gram[(int64_t)lj * ld_gram + li];
        double dot = dot_v - (double)n_genes * zr_a[a] * zr_b[b];
        double denom = sqrt(nsq_a[a] * nsq_b[b]);
        dist = 1.0 - dot / denom;
    }
    out_colmajor[(int64_t)b * m_a + a] = dist;
    if (same_block && a != b) {
        out_colmajor[(int64_t)a * m_a + b] = dist;
    }
}

void run_spearman_gemm(
    const int* a_i, const int* a_p, const double* a_x, int m_a, int nnz_a,
    const int* b_i, const int* b_p, const double* b_x, int m_b, int nnz_b,
    bool same_block, int n_genes, double* result)
{
    std::vector<float> av(nnz_a);
    std::vector<double> azr(m_a), ansq(m_a);
    spearman_shifted_ranks_omp(a_p, a_x, n_genes, m_a, av, azr, ansq);

    std::vector<float> bv;
    std::vector<double> bzr, bnsq;
    if (!same_block) {
        bv.resize(nnz_b); bzr.resize(m_b); bnsq.resize(m_b);
        spearman_shifted_ranks_omp(b_p, b_x, n_genes, m_b, bv, bzr, bnsq);
    }

    // Tile width keeps 2 * F * B_tile * 4 <= 256 MiB and B_tile^2 * 4 <= 256 MiB.
    int max_b_f = (n_genes > 0) ? (int)((256ULL * 1024 * 1024) / (8ULL * n_genes)) : 4096;
    int B_tile = std::min(4096, std::max(32, max_b_f));
    B_tile = std::min(B_tile, std::max(m_a, m_b));
    if (B_tile < 1) B_tile = 1;

    int32_t *d_ap = nullptr, *d_ai = nullptr, *d_bp = nullptr, *d_bi = nullptr;
    float *d_av = nullptr, *d_bv = nullptr, *d_Va = nullptr, *d_Vb = nullptr, *d_gram = nullptr;
    double *d_azr = nullptr, *d_ansq = nullptr, *d_bzr = nullptr, *d_bnsq = nullptr, *d_out = nullptr;

    gpuMallocChk(&d_ap, (size_t)(m_a + 1) * sizeof(int32_t));
    gpuMallocChk(&d_ai, std::max<size_t>(1, nnz_a) * sizeof(int32_t));
    gpuMallocChk(&d_av, std::max<size_t>(1, nnz_a) * sizeof(float));
    gpuMallocChk(&d_azr, (size_t)m_a * sizeof(double));
    gpuMallocChk(&d_ansq, (size_t)m_a * sizeof(double));
    cudaMemcpy(d_ap, a_p, (size_t)(m_a + 1) * sizeof(int32_t), cudaMemcpyHostToDevice);
    if (nnz_a > 0) {
        cudaMemcpy(d_ai, a_i, (size_t)nnz_a * sizeof(int32_t), cudaMemcpyHostToDevice);
        cudaMemcpy(d_av, av.data(), (size_t)nnz_a * sizeof(float), cudaMemcpyHostToDevice);
    }
    cudaMemcpy(d_azr, azr.data(), (size_t)m_a * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(d_ansq, ansq.data(), (size_t)m_a * sizeof(double), cudaMemcpyHostToDevice);

    if (same_block) {
        d_bp = d_ap; d_bi = d_ai; d_bv = d_av; d_bzr = d_azr; d_bnsq = d_ansq;
    } else {
        gpuMallocChk(&d_bp, (size_t)(m_b + 1) * sizeof(int32_t));
        gpuMallocChk(&d_bi, std::max<size_t>(1, nnz_b) * sizeof(int32_t));
        gpuMallocChk(&d_bv, std::max<size_t>(1, nnz_b) * sizeof(float));
        gpuMallocChk(&d_bzr, (size_t)m_b * sizeof(double));
        gpuMallocChk(&d_bnsq, (size_t)m_b * sizeof(double));
        cudaMemcpy(d_bp, b_p, (size_t)(m_b + 1) * sizeof(int32_t), cudaMemcpyHostToDevice);
        if (nnz_b > 0) {
            cudaMemcpy(d_bi, b_i, (size_t)nnz_b * sizeof(int32_t), cudaMemcpyHostToDevice);
            cudaMemcpy(d_bv, bv.data(), (size_t)nnz_b * sizeof(float), cudaMemcpyHostToDevice);
        }
        cudaMemcpy(d_bzr, bzr.data(), (size_t)m_b * sizeof(double), cudaMemcpyHostToDevice);
        cudaMemcpy(d_bnsq, bnsq.data(), (size_t)m_b * sizeof(double), cudaMemcpyHostToDevice);
    }

    gpuMallocChk(&d_Va, std::max<size_t>(1, (size_t)n_genes * B_tile) * sizeof(float));
    gpuMallocChk(&d_Vb, std::max<size_t>(1, (size_t)n_genes * B_tile) * sizeof(float));
    gpuMallocChk(&d_gram, (size_t)B_tile * B_tile * sizeof(float));
    gpuMallocChk(&d_out, (size_t)m_a * m_b * sizeof(double));

    cublasHandle_t handle = g3s_use_tf32() ? pc_cublas_handle_tf32() : pc_cublas_handle();
    const float alpha = 1.0f, beta = 0.0f;

    int nb_a = (m_a + B_tile - 1) / B_tile;
    int nb_b = (m_b + B_tile - 1) / B_tile;
    for (int bi = 0; bi < nb_a; ++bi) {
        int ca0 = bi * B_tile, la = std::min(B_tile, m_a - ca0);
        cudaMemset(d_Va, 0, (size_t)n_genes * la * sizeof(float));
        g3s_scatter_v_block<<<la, 256>>>(d_ap, d_ai, d_av, ca0, la, n_genes, d_Va);

        int bj_start = same_block ? bi : 0;
        for (int bj = bj_start; bj < nb_b; ++bj) {
            int cb0 = bj * B_tile, lb = std::min(B_tile, m_b - cb0);
            const float* ptr_B = d_Va;
            if (!same_block || bj != bi) {
                cudaMemset(d_Vb, 0, (size_t)n_genes * lb * sizeof(float));
                g3s_scatter_v_block<<<lb, 256>>>(d_bp, d_bi, d_bv, cb0, lb, n_genes, d_Vb);
                ptr_B = d_Vb;
            }
            cublasSgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N,
                        la, lb, n_genes,
                        &alpha, d_Va, n_genes,
                        ptr_B, n_genes,
                        &beta, d_gram, la);

            dim3 blk(16, 16);
            dim3 grd((la + 15) / 16, (lb + 15) / 16);
            g3s_finalize_tile<<<grd, blk>>>(
                d_gram, la, d_azr, d_ansq, d_bzr, d_bnsq,
                ca0, la, cb0, lb, m_a, n_genes, same_block ? 1 : 0, d_out);
            gpuErrchk(cudaPeekAtLastError());
        }
    }

    cudaMemcpy(result, d_out, (size_t)m_a * m_b * sizeof(double), cudaMemcpyDeviceToHost);

    cudaFree(d_out); cudaFree(d_gram); cudaFree(d_Va); cudaFree(d_Vb);
    cudaFree(d_ap); cudaFree(d_ai); cudaFree(d_av); cudaFree(d_azr); cudaFree(d_ansq);
    if (!same_block) {
        cudaFree(d_bp); cudaFree(d_bi); cudaFree(d_bv); cudaFree(d_bzr); cudaFree(d_bnsq);
    }
}

} // namespace

bool gades3_spearman_try_sparse_same(
    const int* csc_i, const int* csc_p, const double* csc_x,
    double* result, int n_genes, int n_cells, int nnz)
{
    if (g3s_disabled()) return false;
    if (n_cells <= 0) return true;
    PcKernelTimer _kt;
    run_spearman_gemm(csc_i, csc_p, csc_x, n_cells, nnz,
                      csc_i, csc_p, csc_x, n_cells, nnz,
                      true, n_genes, result);
    return true;
}

bool gades3_spearman_try_sparse_diff(
    const int* a_i, const int* a_p, const double* a_x,
    const int* b_i, const int* b_p, const double* b_x,
    double* result, int n_genes, int n_cells_a, int n_cells_b,
    int nnz_a, int nnz_b)
{
    if (g3s_disabled()) return false;
    if (n_cells_a <= 0 || n_cells_b <= 0) return true;
    PcKernelTimer _kt;
    run_spearman_gemm(a_i, a_p, a_x, n_cells_a, nnz_a,
                      b_i, b_p, b_x, n_cells_b, nnz_b,
                      false, n_genes, result);
    return true;
}
