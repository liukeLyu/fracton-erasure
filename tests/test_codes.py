import itertools

import numpy as np
import pytest

from fracton_erasure import CODES, checkerboard, haah, haah_k, rank, toric3d, toric_layers, xcube

SMALL = [
    ("xcube", [2, 3, 4, 5, 6]),
    ("checkerboard", [2, 4, 6, 8]),
    ("haah", [2, 3, 4, 5, 6, 7, 8]),
    ("toric3d", [2, 3, 4]),
    ("toric_layers", [2, 3, 4, 5]),
]


@pytest.mark.parametrize("name,sizes", SMALL)
def test_known_k_and_commutation(name: str, sizes: list[int]) -> None:
    for L in sizes:
        code = CODES[name](L)
        assert code.commutes()
        assert code.k() == code.k_expected, (name, L)


def test_closed_forms_of_k() -> None:
    for L in (2, 4, 6):
        assert xcube(L).k_expected == 6 * L - 3
        assert checkerboard(L).k_expected == 6 * L - 6
        assert toric_layers(L).k_expected == 2 * L
    for m in range(1, 6):
        assert haah_k(2**m) == 4 * 2**m - 2
    assert [haah_k(L) for L in (3, 5, 7, 15)] == [2, 2, 2, 50]


@pytest.mark.parametrize("L", [2, 3, 4, 5, 6])
def test_xcube_check_ranks(L: int) -> None:
    code = xcube(L)
    assert code.rank_x() == L**3 - 3 * L + 2
    assert code.rank_z() == 2 * L**3 - 3 * L + 1


def test_sizes_and_check_weights() -> None:
    L = 4
    c = xcube(L)
    assert c.n == 3 * L**3 and c.hx.shape[0] == L**3 and c.hz.shape[0] == 3 * L**3
    assert set(np.diff(c.hx.indptr)) == {12} and set(np.diff(c.hz.indptr)) == {4}
    t = toric3d(L)
    assert set(np.diff(t.hx.indptr)) == {6} and set(np.diff(t.hz.indptr)) == {4}
    h = haah(L)
    assert h.n == 2 * L**3 and set(np.diff(h.hx.indptr)) == {8}
    cb = checkerboard(L)
    assert cb.n == L**3 and (cb.hx != cb.hz).nnz == 0


def test_xcube_columns_are_dual_plaquettes() -> None:
    """Each edge of the X-cube lies in exactly four cubes, which surround it (the plaquette Ising model)."""
    L = 4
    c = xcube(L)
    csc = c.hx.tocsc()
    for q in range(0, c.n, 17):
        cubes = c.x_check_pos[csc.indices[csc.indptr[q] : csc.indptr[q + 1]]]
        assert len(cubes) == 4
        d = (cubes - c.qubit_pos[q] + L / 2) % L - L / 2  # periodic offsets
        assert np.allclose(np.abs(d), np.abs(d[0]))  # all at the same distance pattern (0, 1/2, 1/2)
        assert sorted(np.abs(d[0])) == [0.0, 0.5, 0.5]


def test_relabelling_keeps_geometry() -> None:
    """Every check's qubits sit within distance ~1 of the check (periodic), whatever the relabelling."""
    for build, L in [(xcube, 4), (haah, 4), (checkerboard, 4), (toric3d, 4), (toric_layers, 4)]:
        c = build(L)
        for h, pos in ((c.hx, c.x_check_pos), (c.hz, c.z_check_pos)):
            for i in range(0, h.shape[0], 5):
                qs = h.indices[h.indptr[i] : h.indptr[i + 1]]
                d = (c.qubit_pos[qs] - pos[i] + L / 2) % L - L / 2
                assert np.abs(d).max() <= 1.0 + 1e-9


def test_haah_rank_symmetry() -> None:
    for L in (2, 3, 4):
        c = haah(L)
        assert rank(c.hx) == rank(c.hz)


def _find(parent: list[int], i: int) -> int:
    """Union-find root of i."""
    while parent[i] != i:
        parent[i] = parent[parent[i]]
        i = parent[i]
    return i


def test_toric3d_rank_counts_clusters() -> None:
    """rank H_X|_E = L^3 - (number of clusters of the graph of erased edges), for the 3D toric code."""
    L = 3
    c = toric3d(L)
    rng = np.random.default_rng(5)
    csc = c.hx.tocsc()
    for _ in range(5):
        e = rng.random(c.n) < 0.3
        parent = list(range(L**3))
        for q in np.flatnonzero(e):
            u, v = csc.indices[csc.indptr[q] : csc.indptr[q + 1]]
            parent[_find(parent, int(u))] = _find(parent, int(v))
        clusters = len({_find(parent, i) for i in range(L**3)})
        assert rank(c.hx[:, e]) == L**3 - clusters


def test_xcube_plaquette_ising_identity_brute_force() -> None:
    """rank H_X|_E = L^3 - log2 Omega(E) at L = 2: Omega(E) = number of ground states of
    H = -sum_{e in E} s_{c1(e)} s_{c2(e)} s_{c3(e)} s_{c4(e)}, counted over all 2^8 spin configurations."""
    L = 2
    c = xcube(L)
    h = c.hx.toarray() % 2  # (8 cubes, 24 edges)
    spins = np.array(list(itertools.product((1, -1), repeat=L**3)))  # (256, 8)
    rng = np.random.default_rng(11)
    for trial in range(30):
        e = rng.random(c.n) < rng.random()
        if trial == 0:
            e[:] = False
        if not e.any():
            omega = len(spins)
        else:
            # product over the cubes of each erased edge (cubes repeated an even number of times cancel)
            prods = np.prod(np.where(h[:, e][None, :, :] == 1, spins[:, :, None], 1), axis=1)  # (256, |E|)
            energy = -prods.sum(axis=1)
            omega = int((energy == energy.min()).sum())
            assert energy.min() == -int(e.sum())  # unfrustrated: every coupling can be satisfied
        assert rank(c.hx[:, e]) == L**3 - int(np.log2(omega))
