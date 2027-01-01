"""Matrix-free exact Top-K nearest neighbors (FlashGADES)."""

from __future__ import annotations

import numpy as np
import scipy.sparse

from ._backend import backend as _backend
from .distance import _metric_code, _prepare_dense, _prepare_sparse, _resolve_backend


def knn(
    X,
    k: int = 30,
    metric: str = "kendall",
    backend: str = "auto",
    block_size: int | None = None,
    return_sparse: bool = False,
):
    """Compute exact k-nearest neighbors between columns of X without materializing C x C.

    Computes all exact pairwise distances in B x B tiles and fuses Top-K
    maintenance on the fly, requiring O(n_samples * k + B^2) memory instead of
    O(n_samples^2).

    Parameters
    ----------
    X : array-like of shape (n_features, n_samples) or scipy.sparse matrix
        Input data matrix (genes x cells).
    k : int
        Number of nearest neighbors per sample (excluding self). Must satisfy
        ``1 <= k < n_samples``.
    metric : str
        One of: 'euclidean', 'cosine', 'pearson', 'manhattan', 'spearman',
        'kendall'.
    backend : str
        'gpu', 'cpu', or 'auto' (GPU if available).
    block_size : int, optional
        Tile width B for block streaming. Defaults to backend auto-selection.
    return_sparse : bool
        If True, return a ``scipy.sparse.csr_matrix`` of shape
        ``(n_samples, n_samples)`` compatible with ``adata.obsp["distances"]``.
        Otherwise return ``(indices, distances)``.

    Returns
    -------
    indices : numpy.ndarray of shape (n_samples, k), dtype int32
        Column indices of the k nearest neighbors sorted ascending by distance.
    distances : numpy.ndarray of shape (n_samples, k), dtype float64
        Exact distances to the k nearest neighbors.
    """
    be = _resolve_backend(backend)
    mc = _metric_code(metric)

    if not isinstance(k, (int, np.integer)) or k < 1:
        raise ValueError(f"k must be a positive integer, got {k}")
    k = int(k)

    bs = 0
    if block_size is not None:
        if not isinstance(block_size, (int, np.integer)) or block_size < 1:
            raise ValueError(f"block_size must be a positive integer, got {block_size}")
        bs = int(block_size)

    if scipy.sparse.issparse(X):
        indices, indptr, data, n, m, nnz = _prepare_sparse(X)
        if k >= m:
            raise ValueError(f"k ({k}) must be strictly less than n_samples ({m})")
        out_idx = np.empty((m, k), dtype=np.int32, order="C")
        out_dist = np.empty((m, k), dtype=np.float64, order="C")
        fn = (
            _backend.gpu.gades_flash_knn_sparse_gpu
            if be == "gpu"
            else _backend.cpu.gades_flash_knn_sparse_cpu
        )
        rc = fn(
            indices.ctypes.data_as(fn.argtypes[0]),
            indptr.ctypes.data_as(fn.argtypes[1]),
            data.ctypes.data_as(fn.argtypes[2]),
            n,
            m,
            nnz,
            k,
            mc,
            bs,
            out_idx.ctypes.data_as(fn.argtypes[9]),
            out_dist.ctypes.data_as(fn.argtypes[10]),
        )
    else:
        X_f = _prepare_dense(X)
        n, m = X_f.shape
        if k >= m:
            raise ValueError(f"k ({k}) must be strictly less than n_samples ({m})")
        out_idx = np.empty((m, k), dtype=np.int32, order="C")
        out_dist = np.empty((m, k), dtype=np.float64, order="C")
        fn = (
            _backend.gpu.gades_flash_knn_dense_gpu
            if be == "gpu"
            else _backend.cpu.gades_flash_knn_dense_cpu
        )
        rc = fn(
            X_f.ctypes.data_as(fn.argtypes[0]),
            n,
            m,
            k,
            mc,
            bs,
            out_idx.ctypes.data_as(fn.argtypes[6]),
            out_dist.ctypes.data_as(fn.argtypes[7]),
        )

    if rc != 0:
        raise RuntimeError(f"FlashGADES kNN backend returned error code {rc}")

    if return_sparse:
        csr_indptr = np.arange(0, (m + 1) * k, k, dtype=np.int32)
        return scipy.sparse.csr_matrix(
            (out_dist.ravel(), out_idx.ravel(), csr_indptr),
            shape=(m, m),
            dtype=np.float64,
        )

    return out_idx, out_dist
