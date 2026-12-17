import numpy as np
import pytest
import scipy.sparse as sp

from fracton_erasure import (
    CODES,
    CSSCode,
    checkerboard,
    haah,
    half_loss_threshold,
    k_lost_direct,
    loss_curve,
    loss_points,
    ramp,
    random_loss_curve,
    rank,
    toric_layers,
    x_type_loss,
    xcube,
)

CASES = [("xcube", 4), ("checkerboard", 4), ("haah", 4), ("toric3d", 4), ("toric_layers", 4), ("haah", 3)]


@pytest.mark.parametrize("name,L", CASES)
def test_curve_matches_direct_formula(name: str, L: int) -> None:
    code = CODES[name](L)
    rng = np.random.default_rng(7)
    curve = random_loss_curve(code, rng)
    assert curve.k_lost[0] == 0 and curve.k_lost[-1] == code.k() == curve.k
    for N in range(0, code.n + 1, max(1, code.n // 23)):
        e = np.zeros(code.n, bool)
        e[curve.order[:N]] = True
        assert curve.k_lost[N] == k_lost_direct(code, e)


@pytest.mark.parametrize("name,L", CASES)
def test_increments_are_zero_or_one(name: str, L: int) -> None:
    code = CODES[name](L)
    rng = np.random.default_rng(1)
    for _ in range(5):
        c = random_loss_curve(code, rng)
        assert set(np.unique(np.diff(c.k_lost))) <= {0, 1}
        assert not np.any((c.a == 1) & (c.b == 1))  # an erasure never does both
        assert c.a.sum() == code.rank_x() and c.b.sum() == code.rank_z()  # sum rules


@pytest.mark.parametrize("name,L", CASES)
def test_complement_identity(name: str, L: int) -> None:
    """k_X(E) + k_Z(E^c) = k, with k_X computed directly by exchanging the roles of H_X and H_Z."""
    code = CODES[name](L)
    rx = code.rank_x()
    k = code.k()
    rng = np.random.default_rng(2)
    for _ in range(8):
        e = rng.random(code.n) < rng.random()
        kx = int(e.sum()) - rank(code.hz[:, e]) - rx + rank(code.hx[:, ~e])
        assert kx + k_lost_direct(code, ~e) == k


def test_x_type_curve_from_reversed_order() -> None:
    code = xcube(3)
    order = np.random.default_rng(4).permutation(code.n)
    kx = x_type_loss(code, loss_curve(code, order[::-1]))
    rx = code.rank_x()
    for N in range(0, code.n + 1, 9):
        e = np.zeros(code.n, bool)
        e[order[:N]] = True
        assert kx[N] == int(e.sum()) - rank(code.hz[:, e]) - rx + rank(code.hx[:, ~e])


@pytest.mark.parametrize("L", [4, 6])
def test_self_dual_code_is_symmetric_about_half(L: int) -> None:
    """If H_X = H_Z (checkerboard), k_lost(E) + k_lost(E^c) = k for every E. Pairing each order with its reverse
    makes the averaged loss curve exactly symmetric, so the half-loss point is exactly n/2."""
    code = checkerboard(L)
    rng = np.random.default_rng(9)
    curves = []
    for _ in range(10):
        order = rng.permutation(code.n)
        fwd, rev = loss_curve(code, order), loss_curve(code, order[::-1])
        assert np.array_equal(fwd.k_lost + rev.k_lost[::-1], np.full(code.n + 1, code.k()))
        curves += [fwd, rev]
    mean = np.mean([c.k_lost / c.k for c in curves], axis=0)
    assert np.allclose(mean + mean[::-1], 1.0)
    assert mean[code.n // 2] == pytest.approx(0.5)
    assert half_loss_threshold(curves) == pytest.approx(0.5, abs=1.0 / code.n)


def test_toric_layers_threshold_near_one_half() -> None:
    code = toric_layers(4)
    rng = np.random.default_rng(9)
    curves = [random_loss_curve(code, rng) for _ in range(60)]
    assert abs(half_loss_threshold(curves) - 0.5) < 0.03


def test_loss_points_and_ramp() -> None:
    k_lost = np.array([0, 0, 1, 1, 2, 3, 3, 4])
    assert loss_points(k_lost, 4, [0.25, 0.5, 0.75, 1.0]) == [2, 4, 5, 7]
    code = haah(4)
    c = random_loss_curve(code, np.random.default_rng(3))
    R, W = ramp(c)
    assert R >= 1.0 - 2.0 / c.k  # at least one erasure per lost qubit, up to quartile rounding
    assert W == pytest.approx(R * c.k / 2 / c.n)


def _gf2_kernel(h: np.ndarray) -> np.ndarray:
    """Rows spanning {z : h z = 0 mod 2}, by elimination on [h^T | I]."""
    r, n = h.shape
    aug = np.concatenate([h.T % 2, np.eye(n, dtype=np.int64)], axis=1).astype(np.uint8)
    row = 0
    for col in range(r):
        hits = np.nonzero(aug[row:, col])[0]
        if hits.size == 0:
            continue
        p = row + hits[0]
        aug[[row, p]] = aug[[p, row]]
        for i in np.nonzero(aug[:, col])[0]:
            if i != row:
                aug[i] ^= aug[row]
        row += 1
        if row == n:
            break
    return aug[row:, r:]


def test_dense_random_code_has_unit_ramp() -> None:
    """Codes whose restricted check matrices have maximal rank lose one logical qubit per erasure (R = 1)."""
    rng = np.random.default_rng(0)
    n, r = 80, 30
    hx = (rng.random((r, n)) < 0.5).astype(np.int64)
    hz = (rng.integers(0, 2, (r, n - r)) @ _gf2_kernel(hx)) % 2
    z = np.zeros((1, 3))
    code = CSSCode("random", 1, sp.csr_matrix(hx), sp.csr_matrix(hz), np.zeros((n, 3)), z, z, 0)
    assert code.commutes()
    assert code.k() == n - 2 * r
    R = np.mean([ramp(random_loss_curve(code, rng))[0] for _ in range(10)])
    assert R == pytest.approx(1.0, abs=0.15)
