import gades
import numpy as np
import pytest
import scipy.sparse
from numpy.testing import assert_allclose

ALL_METRICS = ["euclidean", "cosine", "pearson", "manhattan", "spearman", "kendall"]


def _brute_force_topk(D: np.ndarray, k: int):
    m = D.shape[0]
    idx = np.empty((m, k), dtype=np.int32)
    dist = np.empty((m, k), dtype=np.float64)
    for r in range(m):
        row = D[r].copy()
        row[r] = np.inf
        # Stable lex sort by (distance, col_index)
        order = np.lexsort((np.arange(m), row))[:k]
        idx[r] = order
        dist[r] = row[order]
    return idx, dist


def _make_binary_sparse(seed=10, n_genes=120, n_cells=36, p=0.18):
    rng = np.random.default_rng(seed)
    X = (rng.random((n_genes, n_cells)) < p).astype(np.float64)
    return scipy.sparse.csc_matrix(X)


def _make_umi_sparse(seed=20, n_genes=120, n_cells=36):
    """Integer UMI counts with core {1..7} + heavy tail > 15."""
    rng = np.random.default_rng(seed)
    mask = rng.random((n_genes, n_cells)) < 0.25
    vals = rng.geometric(p=0.45, size=(n_genes, n_cells)).astype(np.float64)
    # Inject a few tail values > 15
    tail = rng.random((n_genes, n_cells)) < 0.015
    vals[tail] = rng.integers(16, 120, size=int(tail.sum())).astype(np.float64)
    X = np.where(mask, vals, 0.0)
    return scipy.sparse.csc_matrix(X)


def _make_nonneg_float_sparse(seed=30, n_genes=100, n_cells=30):
    rng = np.random.default_rng(seed)
    mask = rng.random((n_genes, n_cells)) < 0.25
    vals = np.log1p(rng.exponential(scale=3.0, size=(n_genes, n_cells)))
    X = np.where(mask, vals, 0.0)
    return scipy.sparse.csc_matrix(X)


class TestFlashKnnCPU:
    @pytest.mark.parametrize("metric", ALL_METRICS)
    def test_dense_multitile_matches_full(self, metric):
        rng = np.random.default_rng(42)
        X = rng.standard_normal((80, 28))
        D = gades.distance(X, metric=metric, backend="cpu")
        _, ref_dist = _brute_force_topk(D, k=7)

        idx, dist = gades.knn(X, k=7, metric=metric, backend="cpu", block_size=9)
        assert idx.shape == (28, 7)
        assert dist.shape == (28, 7)
        assert_allclose(dist, ref_dist, rtol=1e-4, atol=1e-5)
        # Verify neighbor indices achieve identical distances (handles tie-order)
        for r in range(28):
            assert r not in idx[r]
            assert len(set(idx[r].tolist())) == 7
            assert_allclose(D[r, idx[r]], dist[r], rtol=1e-4, atol=1e-5)

    @pytest.mark.parametrize("metric", ALL_METRICS)
    def test_sparse_multitile_matches_full(self, metric):
        X = _make_umi_sparse(seed=21, n_genes=90, n_cells=25)
        D = gades.distance(X, metric=metric, backend="cpu")
        _, ref_dist = _brute_force_topk(D, k=6)

        idx, dist = gades.knn(X, k=6, metric=metric, backend="cpu", block_size=8)
        assert_allclose(dist, ref_dist, rtol=1e-4, atol=1e-5)
        for r in range(25):
            assert r not in idx[r]
            assert_allclose(D[r, idx[r]], dist[r], rtol=1e-4, atol=1e-5)

    def test_return_sparse_csr_graph(self):
        X = _make_binary_sparse(seed=11, n_genes=60, n_cells=20)
        idx, dist = gades.knn(X, k=5, metric="kendall", backend="cpu", block_size=7)
        G = gades.knn(
            X, k=5, metric="kendall", backend="cpu", block_size=7, return_sparse=True
        )
        assert scipy.sparse.isspmatrix_csr(G)
        assert G.shape == (20, 20)
        assert G.nnz == 20 * 5
        for r in range(20):
            s, e = G.indptr[r], G.indptr[r + 1]
            assert np.array_equal(G.indices[s:e], idx[r])
            assert_allclose(G.data[s:e], dist[r], atol=1e-12)

    def test_validation_errors(self):
        X = np.ones((10, 5))
        with pytest.raises(ValueError, match="positive"):
            gades.knn(X, k=0, backend="cpu")
        with pytest.raises(ValueError, match="strictly less"):
            gades.knn(X, k=5, backend="cpu")
        with pytest.raises(ValueError, match="block_size"):
            gades.knn(X, k=2, block_size=0, backend="cpu")


@pytest.mark.gpu
class TestGades3GPU:
    @pytest.fixture(autouse=True)
    def _need_gpu(self):
        if not gades.has_gpu():
            pytest.skip("No CUDA GPU available")

    @pytest.mark.parametrize("metric", ["kendall", "manhattan", "spearman"])
    @pytest.mark.parametrize(
        "maker", [_make_binary_sparse, _make_umi_sparse, _make_nonneg_float_sparse]
    )
    def test_sparse_tiers_match_cpu(self, metric, maker):
        X = maker()
        D_gpu = gades.distance(X, metric=metric, backend="gpu")
        D_cpu = gades.distance(X, metric=metric, backend="cpu")
        tol = 1e-10 if metric in ("kendall", "manhattan") else 1e-5
        assert_allclose(D_gpu, D_cpu, rtol=tol, atol=tol)

        # Pairwise different_blocks parity
        A, B = X[:, :15], X[:, 15:]
        P_gpu = gades.pairwise_distance(A, B, metric=metric, backend="gpu")
        P_cpu = gades.pairwise_distance(A, B, metric=metric, backend="cpu")
        assert_allclose(P_gpu, P_cpu, rtol=tol, atol=tol)

    @pytest.mark.parametrize("metric", ALL_METRICS)
    @pytest.mark.parametrize(
        "maker", [_make_binary_sparse, _make_umi_sparse, _make_nonneg_float_sparse]
    )
    def test_flash_knn_sparse_gpu_matches_cpu(self, metric, maker):
        X = maker()
        D_cpu = gades.distance(X, metric=metric, backend="cpu")
        _, ref_dist = _brute_force_topk(D_cpu, k=8)

        idx, dist = gades.knn(X, k=8, metric=metric, backend="gpu", block_size=11)
        tol = 1e-9 if metric in ("kendall", "manhattan") else 1e-4
        assert_allclose(dist, ref_dist, rtol=tol, atol=tol)
        for r in range(X.shape[1]):
            assert r not in idx[r]
            assert len(set(idx[r].tolist())) == 8
