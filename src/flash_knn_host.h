#ifndef FLASH_KNN_HOST_H
#define FLASH_KNN_HOST_H

// Shared pure-C++ host helpers for FlashGADES tiled Top-K kNN (used by both
// flash_knn.cpp and flash_knn.cu to eliminate duplication).

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

static inline bool flash_knn_is_better(double d, int32_t idx, double cur_d, int32_t cur_idx) {
    if (std::isnan(d)) return false;
    if (std::isnan(cur_d)) return true;
    return (d < cur_d) || (d == cur_d && idx < cur_idx);
}

static inline void flash_knn_init_host(int n_samples, int k, int32_t* out_idx, double* out_dist) {
    const double inf = std::numeric_limits<double>::infinity();
    const size_t total = (size_t)n_samples * (size_t)k;
    std::fill(out_idx, out_idx + total, INT32_MAX);
    std::fill(out_dist, out_dist + total, inf);
}

static inline void flash_knn_merge_tile_host(
    const double* tile, int ca0, int la, int cb0, int lb,
    int k, bool transpose_view, int32_t* out_idx, double* out_dist)
{
    int n_rows = transpose_view ? lb : la;
    int n_cols = transpose_view ? la : lb;
    int row_base = transpose_view ? cb0 : ca0;
    int col_base = transpose_view ? ca0 : cb0;

    #pragma omp parallel for schedule(static)
    for (int lr = 0; lr < n_rows; ++lr) {
        int r_glob = row_base + lr;
        size_t off = (size_t)r_glob * (size_t)k;
        int32_t* r_idx = out_idx + off;
        double* r_dist = out_dist + off;

        int wp = 0;
        for (int t = 1; t < k; ++t) {
            if (flash_knn_is_better(r_dist[wp], r_idx[wp], r_dist[t], r_idx[t])) wp = t;
        }
        double wd = r_dist[wp];
        int32_t wi = r_idx[wp];

        for (int lc = 0; lc < n_cols; ++lc) {
            int c_glob = col_base + lc;
            if (c_glob == r_glob) continue;
            double d = transpose_view
                ? tile[(size_t)lr * (size_t)la + (size_t)lc]
                : tile[(size_t)lc * (size_t)la + (size_t)lr];
            if (flash_knn_is_better(d, c_glob, wd, wi)) {
                r_dist[wp] = d;
                r_idx[wp] = c_glob;
                wp = 0;
                for (int t = 1; t < k; ++t) {
                    if (flash_knn_is_better(r_dist[wp], r_idx[wp], r_dist[t], r_idx[t])) wp = t;
                }
                wd = r_dist[wp];
                wi = r_idx[wp];
            }
        }
    }
}

static inline void flash_knn_sort_rows_host(
    int n_samples, int k, int32_t* out_idx, double* out_dist)
{
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < n_samples; ++r) {
        size_t off = (size_t)r * (size_t)k;
        std::vector<std::pair<double, int32_t>> pairs(k);
        for (int t = 0; t < k; ++t) pairs[t] = {out_dist[off + t], out_idx[off + t]};
        std::sort(pairs.begin(), pairs.end(),
                  [](const std::pair<double, int32_t>& a, const std::pair<double, int32_t>& b) {
                      return flash_knn_is_better(a.first, a.second, b.first, b.second);
                  });
        for (int t = 0; t < k; ++t) {
            out_dist[off + t] = pairs[t].first;
            out_idx[off + t] = pairs[t].second;
        }
    }
}

struct FlashCscSlice {
    std::vector<int> indptr;
    std::vector<int> indices;
    std::vector<double> data;
    int nnz = 0;
};

static inline FlashCscSlice flash_knn_slice_csc(
    const int* indptr, const int* indices, const double* data, int c0, int len)
{
    FlashCscSlice s;
    s.indptr.resize(len + 1);
    int base = indptr[c0], end = indptr[c0 + len];
    s.nnz = end - base;
    for (int j = 0; j <= len; ++j) s.indptr[j] = indptr[c0 + j] - base;
    if (s.nnz > 0) {
        s.indices.assign(indices + base, indices + end);
        s.data.assign(data + base, data + end);
    } else {
        s.indices.resize(1, 0);
        s.data.resize(1, 0.0);
    }
    return s;
}

#endif // FLASH_KNN_HOST_H
