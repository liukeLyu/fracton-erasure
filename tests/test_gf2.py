import numpy as np
import pytest
import scipy.sparse as sp

from fracton_erasure import columns_as_ints, prefix_ranks, rank, rank_dense, xcube


@pytest.mark.parametrize("shape", [(5, 9), (20, 12), (33, 70), (64, 64), (130, 40)])
def test_rank_matches_dense(shape: tuple[int, int]) -> None:
    rng = np.random.default_rng(sum(shape))
    for density in (0.05, 0.2, 0.5):
        a = (rng.random(shape) < density).astype(np.uint8)
        assert rank(a) == rank_dense(a)
        assert rank(sp.csr_matrix(a)) == rank_dense(a)


def test_rank_dense_known_cases() -> None:
    assert rank_dense(np.eye(7, dtype=np.uint8)) == 7
    assert rank_dense(np.ones((4, 6), np.uint8)) == 1
    assert rank_dense(np.array([[1, 1, 0], [0, 1, 1], [1, 0, 1]])) == 2  # rows sum to zero mod 2


def test_prefix_ranks_equal_dense_ranks_of_prefixes() -> None:
    rng = np.random.default_rng(3)
    a = (rng.random((40, 90)) < 0.1).astype(np.uint8)
    cols = columns_as_ints(a)
    for _ in range(3):
        order = rng.permutation(a.shape[1])
        ind = prefix_ranks(cols, order)
        cum = np.concatenate([[0], np.cumsum(ind)])
        for N in range(0, a.shape[1] + 1, 7):
            assert cum[N] == rank_dense(a[:, order[:N]])


def test_prefix_ranks_on_a_code_against_dense() -> None:
    code = xcube(4)
    h = code.hx.toarray()
    order = np.random.default_rng(0).permutation(code.n)
    cum = np.concatenate([[0], np.cumsum(prefix_ranks(columns_as_ints(code.hx), order))])
    for N in range(0, code.n + 1, 11):
        assert cum[N] == rank_dense(h[:, order[:N]])
