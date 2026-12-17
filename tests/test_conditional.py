import numpy as np
import pytest

from fracton_erasure import (
    CODES,
    KernelTracker,
    columns_as_ints,
    conditional_rate,
    conditional_rate_curve,
    rank,
    single_erasure_drops,
    toric3d,
)
from fracton_erasure.gf2 import _insert, reduce


@pytest.mark.parametrize("name,L", [("xcube", 4), ("checkerboard", 4), ("haah", 4), ("toric3d", 3)])
def test_tracker_reproduces_incremental_ranks(name: str, L: int) -> None:
    from fracton_erasure import prefix_ranks

    code = CODES[name](L)
    order = np.random.default_rng(0).permutation(code.n)
    t = KernelTracker(code.hx)
    a = np.array([t.erase(int(q)) for q in order], np.uint8)
    assert np.array_equal(a, prefix_ranks(columns_as_ints(code.hx), order))


def _rate_by_brute_force(code: object, order: np.ndarray, N: int) -> float:
    """A(E_N) from an echelon basis of the erased columns: count clean columns outside their span."""
    cols = columns_as_ints(code.hx)
    piv: dict[int, int] = {}
    for q in order[:N]:
        _insert(piv, cols[q])
    clean = order[N:]
    return sum(reduce(piv, cols[q]) != 0 for q in clean) / len(clean)


@pytest.mark.parametrize("name,L", [("xcube", 4), ("checkerboard", 4), ("haah", 4)])
def test_conditional_rate_curve_exact(name: str, L: int) -> None:
    code = CODES[name](L)
    order = np.random.default_rng(1).permutation(code.n)
    start, stop = code.n // 5, code.n // 2
    curve = conditional_rate_curve(code, order, start, stop)
    for j, N in enumerate(range(start, stop + 1)):
        if j % 5 == 0:
            assert curve[j] == pytest.approx(_rate_by_brute_force(code, order, N))
    assert conditional_rate(code, order, stop) == pytest.approx(curve[-1])


def test_conditional_rate_is_expected_next_a() -> None:
    """A(E) equals the fraction of clean qubits q with rank H_X|_{E+q} = rank H_X|_E + 1 (by direct ranks)."""
    code = CODES["xcube"](3)
    order = np.random.default_rng(2).permutation(code.n)
    N = 30
    e = np.zeros(code.n, bool)
    e[order[:N]] = True
    r0 = rank(code.hx[:, e])
    ups = 0
    for q in order[N:]:
        e[q] = True
        ups += rank(code.hx[:, e]) - r0
        e[q] = False
    assert conditional_rate(code, order, N) == pytest.approx(ups / (code.n - N))


def test_drops_are_small_in_toric_code() -> None:
    """In the 3D toric code A changes by O(1/n) per erasure: no single erasure carries a finite drop."""
    code = toric3d(6)
    order = np.random.default_rng(3).permutation(code.n)
    A = conditional_rate_curve(code, order, int(0.2 * code.n), int(0.3 * code.n))
    assert np.abs(single_erasure_drops(A)).max() < 0.05
