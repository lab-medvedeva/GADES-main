#ifndef GADES3_COMMON_CUH
#define GADES3_COMMON_CUH

// Shared RAII device memory, CSC canonicalisation, checked cuBLAS INT8 GEMM,
// and tiled output helpers for GADES 3.0 CUDA kernels.

#include "pc_runtime.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <utility>
#include <vector>
#include <cublas_v2.h>
#include <cuda_runtime.h>

// ─── Runtime switches & alignment ────────────────────────────────────────────

static inline bool g3_disabled() {
    const char* e = std::getenv("GADES_DISABLE_GADES3");
    return e && e[0] && e[0] != '0';
}

static inline int g3_pad16(int x) { return ((x + 15) / 16) * 16; }

// ─── RAII device buffer (zero-leak early returns, checked transfers) ─────────

template <typename T>
class G3DeviceBuf {
public:
    G3DeviceBuf() = default;
    ~G3DeviceBuf() { reset(); }

    G3DeviceBuf(const G3DeviceBuf&) = delete;
    G3DeviceBuf& operator=(const G3DeviceBuf&) = delete;

    void alloc(size_t count) {
        reset();
        size_t n = std::max<size_t>(1, count);
        gpuMallocChk(&ptr_, n * sizeof(T));
        cap_ = n;
    }

    void upload(const T* host_src, size_t count) {
        alloc(count);
        if (count > 0) {
            gpuErrchk(cudaMemcpy(ptr_, host_src, count * sizeof(T), cudaMemcpyHostToDevice));
        }
    }

    void upload(const std::vector<T>& vec) { upload(vec.data(), vec.size()); }

    void zero(size_t count) {
        if (count > 0) {
            gpuErrchk(cudaMemset(ptr_, 0, count * sizeof(T)));
        }
    }

    void download(T* host_dst, size_t count) const {
        if (count > 0) {
            gpuErrchk(cudaMemcpy(host_dst, ptr_, count * sizeof(T), cudaMemcpyDeviceToHost));
        }
    }

    void reset() {
        if (ptr_) {
            cudaFree(ptr_);
            ptr_ = nullptr;
            cap_ = 0;
        }
    }

    T* data() { return ptr_; }
    const T* data() const { return ptr_; }
    explicit operator bool() const { return ptr_ != nullptr; }

private:
    T* ptr_ = nullptr;
    size_t cap_ = 0;
};

// ─── Canonical CSC builder (monotonicity check + private sort/dedup) ─────────

struct G3CanonCSC {
    int n_genes = 0;
    int n_cells = 0;
    std::vector<int32_t> col_ptr;
    std::vector<int32_t> row_idx;
    std::vector<double> vals;
    std::vector<int32_t> nnz_col;
    std::vector<double> l1_norm;
    bool had_duplicates = false;
};

// Canonicalise CSC: verify strict row monotonicity per column in one linear
// pass; if unsorted or duplicated, sort and sum duplicates on a private copy.
// If positive_only is true, drops entries with value <= 0 after summing.
static inline G3CanonCSC g3_canonicalize_csc(
    const int* idx, const int* ptr, const double* x,
    int n_genes, int n_cells, bool positive_only)
{
    G3CanonCSC out;
    out.n_genes = n_genes;
    out.n_cells = n_cells;
    out.col_ptr.resize(n_cells + 1, 0);
    out.nnz_col.resize(n_cells, 0);
    out.l1_norm.resize(n_cells, 0.0);

    bool needs_repair = false;
    int total_keep = 0;
    for (int c = 0; c < n_cells; ++c) {
        int prev_r = -1;
        int cnt = 0;
        double l1 = 0.0;
        for (int k = ptr[c]; k < ptr[c + 1]; ++k) {
            int r = idx[k];
            if (r <= prev_r) needs_repair = true;
            prev_r = r;
            if (!positive_only || x[k] > 0.0) {
                ++cnt;
                l1 += std::fabs(x[k]);
            }
        }
        out.nnz_col[c] = cnt;
        out.l1_norm[c] = l1;
        total_keep += cnt;
        out.col_ptr[c + 1] = total_keep;
    }

    if (!needs_repair) {
        out.row_idx.resize(total_keep);
        out.vals.resize(total_keep);
        for (int c = 0; c < n_cells; ++c) {
            int dst = out.col_ptr[c];
            for (int k = ptr[c]; k < ptr[c + 1]; ++k) {
                if (!positive_only || x[k] > 0.0) {
                    out.row_idx[dst] = idx[k];
                    out.vals[dst] = x[k];
                    ++dst;
                }
            }
        }
        return out;
    }

    out.row_idx.reserve(total_keep);
    out.vals.reserve(total_keep);
    std::vector<std::pair<int32_t, double>> col_buf;
    for (int c = 0; c < n_cells; ++c) {
        int s = ptr[c], e = ptr[c + 1];
        col_buf.clear();
        col_buf.reserve(e - s);
        for (int k = s; k < e; ++k) col_buf.push_back({idx[k], x[k]});
        std::sort(col_buf.begin(), col_buf.end(),
                  [](const std::pair<int32_t, double>& a, const std::pair<int32_t, double>& b) {
                      return a.first < b.first;
                  });
        int cnt = 0;
        double l1 = 0.0;
        size_t i = 0;
        while (i < col_buf.size()) {
            int32_t r = col_buf[i].first;
            double v = col_buf[i].second;
            size_t j = i + 1;
            while (j < col_buf.size() && col_buf[j].first == r) {
                v += col_buf[j].second;
                out.had_duplicates = true;
                ++j;
            }
            if (!positive_only || v > 0.0) {
                out.row_idx.push_back(r);
                out.vals.push_back(v);
                ++cnt;
                l1 += std::fabs(v);
            }
            i = j;
        }
        out.nnz_col[c] = cnt;
        out.l1_norm[c] = l1;
        out.col_ptr[c + 1] = out.col_ptr[c] + cnt;
    }
    return out;
}

// ─── Checked INT8 -> INT32 cuBLAS GEMM (Tensor-Core -> default fallback) ─────

static inline bool g3_gemm_i8(
    cublasHandle_t handle, int m, int n, int k,
    const int8_t* d_A, const int8_t* d_B, int32_t* d_C, int32_t beta = 0)
{
    int32_t alpha = 1;
    cublasStatus_t st = cublasGemmEx(
        handle, CUBLAS_OP_T, CUBLAS_OP_N, m, n, k,
        &alpha, d_A, CUDA_R_8I, k,
        d_B, CUDA_R_8I, k,
        &beta, d_C, CUDA_R_32I, m,
        CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    if (st == CUBLAS_STATUS_SUCCESS) return true;
    st = cublasGemmEx(
        handle, CUBLAS_OP_T, CUBLAS_OP_N, m, n, k,
        &alpha, d_A, CUDA_R_8I, k,
        d_B, CUDA_R_8I, k,
        &beta, d_C, CUDA_R_32I, m,
        CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT);
    return st == CUBLAS_STATUS_SUCCESS;
}

// ─── Scatter column-major la x lb GPU tile into host m_a x m_b result ────────

static inline void g3_scatter_tile_to_host(
    const double* h_tile, int ca0, int la, int cb0, int lb,
    int m_a, bool same_block, double* result)
{
    for (int lj = 0; lj < lb; ++lj) {
        const double* src = h_tile + (size_t)lj * la;
        double* dst = result + (size_t)(cb0 + lj) * m_a + ca0;
        std::copy(src, src + la, dst);
    }
    if (same_block && ca0 != cb0) {
        for (int li = 0; li < la; ++li) {
            double* dst = result + (size_t)(ca0 + li) * m_a + cb0;
            for (int lj = 0; lj < lb; ++lj) {
                dst[lj] = h_tile[(size_t)lj * la + li];
            }
        }
    }
}

// ─── Shared device galloping binary search ───────────────────────────────────

static __device__ inline int g3_gallop_find(
    const int32_t* rows, int& lo, int hi, int32_t target)
{
    if (lo >= hi || rows[lo] > target) return -1;
    if (rows[lo] == target) return lo++;
    int step = 1, pos = lo;
    while (pos + step < hi && rows[pos + step] < target) { pos += step; step <<= 1; }
    int r = (pos + step < hi) ? (pos + step + 1) : hi;
    int l = pos + 1;
    while (l < r) {
        int mid = (l + r) >> 1;
        if (rows[mid] < target) l = mid + 1; else r = mid;
    }
    lo = l;
    if (lo < hi && rows[lo] == target) return lo++;
    return -1;
}

#endif // GADES3_COMMON_CUH
