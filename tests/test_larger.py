"""Checks at larger sizes (each well under a second)."""

import numpy as np
import pytest

from fracton_erasure import (
    CODES,
    KernelTracker,
    columns_as_ints,
    half_loss_threshold,
    prefix_ranks,
    random_loss_curve,
    rank_dense,
    xcube,
)


@pytest.mark.parametrize("L", [8, 12, 16])
def test_xcube_check_ranks_larger(L: int) -> None:
    code = xcube(L)
    assert code.rank_x() == L**3 - 3 * L + 2
    assert code.rank_z() == 2 * L**3 - 3 * L + 1
    assert code.k() == 6 * L - 3


@pytest.mark.parametrize("name,L", [("checkerboard", 16), ("haah", 16), ("toric_layers", 12)])
def test_known_k_larger(name: str, L: int) -> None:
    code = CODES[name](L)
    assert code.k() == code.k_expected


def test_incremental_ranks_against_dense_xcube_6() -> None:
    code = xcube(6)
    hx, hz = code.hx.toarray(), code.hz.toarray()
    order = np.random.default_rng(6).permutation(code.n)
    cx = np.concatenate([[0], np.cumsum(prefix_ranks(columns_as_ints(code.hx), order))])
    cz = np.concatenate([[0], np.cumsum(prefix_ranks(columns_as_ints(code.hz), order[::-1]))])
    for N in range(0, code.n + 1, 37):
        assert cx[N] == rank_dense(hx[:, order[:N]])
        assert cz[code.n - N] == rank_dense(hz[:, order[N:]])


def test_tracker_xcube_8() -> None:
    code = xcube(8)
    order = np.random.default_rng(0).permutation(code.n)
    t = KernelTracker(code.hx)
    a = np.array([t.erase(int(q)) for q in order], np.uint8)
    assert np.array_equal(a, prefix_ranks(columns_as_ints(code.hx), order))


def test_xcube_threshold_rough() -> None:
    code = xcube(8)
    rng = np.random.default_rng(1)
    pc = half_loss_threshold([random_loss_curve(code, rng) for _ in range(40)])
    assert 0.33 < pc < 0.38
