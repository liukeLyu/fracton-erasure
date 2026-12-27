"""CSS codes on an L x L x L periodic cubic lattice.

Each builder returns a :class:`CSSCode` with check matrices ``hx`` (X-type checks, rows) and ``hz`` (Z-type checks),
both sparse 0/1 matrices with one column per qubit, and the coordinates of qubits and checks.

Conventions:
    * Coordinates are in [0, L)^3 with periodic boundary conditions in all three directions.
    * Qubits are sorted by x, y, z. Checks are sorted in a nested-dissection order (by the bit-reversed integer
      parts of their coordinates), which roughly halves to sixths the work of the incremental Gaussian
      elimination compared with a raster order. This only relabels them: always use ``code.qubit_pos`` and
      ``code.x_check_pos`` for geometry.
    * For erasure, ``hx`` is the matrix whose restriction to the erased set counts constraints (Eq. (1) of the
      paper): Z-cycles commute with every X check. Logical classes are cycles modulo Z stabilizers.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
from numpy.typing import NDArray

from .gf2 import rank

Vec3 = tuple[int, int, int]


@dataclass(frozen=True)
class CSSCode:
    """A CSS code: X-type checks ``hx`` (shape (m_x, n)), Z-type checks ``hz`` (shape (m_z, n)), with
    ``hx @ hz.T = 0 mod 2``.

    Attributes:
        name: short name of the code family.
        L: linear size of the periodic box.
        hx, hz: sparse CSR 0/1 check matrices, rows = checks, columns = qubits.
        qubit_pos: float array (n, 3), qubit coordinates in [0, L)^3.
        x_check_pos, z_check_pos: float arrays (m_x, 3) and (m_z, 3), check coordinates.
        k_expected: number of logical qubits according to the literature formula cited by the builder.
    """

    name: str
    L: int
    hx: sp.csr_matrix
    hz: sp.csr_matrix
    qubit_pos: NDArray[np.float64]
    x_check_pos: NDArray[np.float64]
    z_check_pos: NDArray[np.float64]
    k_expected: int

    @property
    def n(self) -> int:
        """Number of physical qubits."""
        return int(self.hx.shape[1])

    def rank_x(self) -> int:
        """GF(2) rank of ``hx``."""
        return rank(self.hx)

    def rank_z(self) -> int:
        """GF(2) rank of ``hz``."""
        return rank(self.hz)

    def k(self) -> int:
        """Number of logical qubits, n - rank H_X - rank H_Z (computed, not looked up)."""
        return self.n - self.rank_x() - self.rank_z()

    def commutes(self) -> bool:
        """True if every X-check commutes with every Z-check."""
        return not ((self.hx @ self.hz.T).toarray() % 2).any()


# ------------------------------------------------------------------------------------------------------------------
# helpers
# ------------------------------------------------------------------------------------------------------------------


def _matrix(rows: list[list[int]], n: int) -> sp.csr_matrix:
    """0/1 CSR matrix from a list of supports; repeated indices cancel mod 2."""
    indptr = np.zeros(len(rows) + 1, np.int64)
    indptr[1:] = np.cumsum([len(r) for r in rows])
    idx = np.fromiter(itertools.chain.from_iterable(rows), np.int64, count=int(indptr[-1]))
    m = sp.csr_matrix((np.ones(len(idx), np.int64), idx, indptr), shape=(len(rows), n))
    m.sum_duplicates()
    m.data %= 2
    m.eliminate_zeros()
    return m


def _raster_order(pos: NDArray[np.float64]) -> NDArray[np.int64]:
    """Permutation sorting points by x, then y, then z."""
    return np.lexsort((pos[:, 2], pos[:, 1], pos[:, 0]))


def _nested_order(pos: NDArray[np.float64], L: int) -> NDArray[np.int64]:
    """Permutation sorting points by the bit-reversed integer parts of (x, y, z), then by position.

    Points far apart in space get nearby labels and vice versa, the ordering used in nested dissection. With
    pivots on the highest set bit it keeps the elimination chains short.
    """
    nb = max(1, (L - 1).bit_length())
    cells = np.floor(pos + 1e-9).astype(np.int64) % L
    rev = np.zeros_like(cells)
    for b in range(nb):
        rev |= ((cells >> b) & 1) << (nb - 1 - b)
    return np.lexsort((pos[:, 2], pos[:, 1], pos[:, 0], rev[:, 2], rev[:, 1], rev[:, 0]))


def _build(
    name: str,
    L: int,
    qubit_pos: NDArray[np.float64],
    hx_rows: list[list[int]],
    x_pos: NDArray[np.float64],
    hz_rows: list[list[int]],
    z_pos: NDArray[np.float64],
    k_expected: int,
) -> CSSCode:
    """Assemble a :class:`CSSCode`, relabelling qubits and checks (see module docstring)."""
    n = len(qubit_pos)
    qo = _raster_order(qubit_pos)
    new_label = np.empty(n, np.int64)
    new_label[qo] = np.arange(n)
    xo, zo = _nested_order(x_pos, L), _nested_order(z_pos, L)
    hx = _matrix([[int(new_label[q]) for q in hx_rows[i]] for i in xo], n)
    hz = _matrix([[int(new_label[q]) for q in hz_rows[i]] for i in zo], n)
    return CSSCode(name, L, hx, hz, qubit_pos[qo], x_pos[xo], z_pos[zo], k_expected)


def _edge_index(L: int) -> Callable[[int, int, int, int], int]:
    """Index of the edge leaving vertex (x, y, z) in direction a (0, 1, 2 = x, y, z) on the L^3 torus."""

    def e(x: int, y: int, z: int, a: int) -> int:
        return (((x % L) * L + (y % L)) * L + (z % L)) * 3 + a

    return e


def _edge_pos(L: int) -> NDArray[np.float64]:
    """Midpoints of the 3 L^3 edges, ordered as in :func:`_edge_index`."""
    pos = np.zeros((3 * L**3, 3))
    e = _edge_index(L)
    for x, y, z in itertools.product(range(L), repeat=3):
        for a in range(3):
            p = [float(x), float(y), float(z)]
            p[a] += 0.5
            pos[e(x, y, z, a)] = p
    return pos


def _unit(a: int) -> Vec3:
    v = [0, 0, 0]
    v[a] = 1
    return (v[0], v[1], v[2])


def _sites(L: int) -> NDArray[np.float64]:
    """Vertex coordinates (x, y, z), x-major."""
    return np.array(list(itertools.product(range(L), repeat=3)), float)


def _vid(L: int, x: int, y: int, z: int) -> int:
    return ((x % L) * L + (y % L)) * L + (z % L)


# ------------------------------------------------------------------------------------------------------------------
# codes
# ------------------------------------------------------------------------------------------------------------------


def xcube(L: int) -> CSSCode:
    """X-cube code (Vijay, Haah, Fu, arXiv:1603.04442): qubits on the n = 3L^3 edges.

    X-checks (``hx``): one per cube, X on its 12 edges (L^3 checks). Z-checks (``hz``): three per vertex, Z on the
    four edges at the vertex lying in one coordinate plane (3L^3 checks).

    k = 6L - 3 (ibid.; general box 2L_x + 2L_y + 2L_z - 3, Shirley, Slagle, Chen, arXiv:1806.08633).
    rank H_X = L^3 - 3L + 2 and rank H_Z = 2L^3 - 3L + 1.

    The columns of ``hx`` are the dual plaquettes of the plaquette Ising model: the four cubes around an edge.
    """
    e = _edge_index(L)
    hx, hz, xpos, zpos = [], [], [], []
    for x, y, z in itertools.product(range(L), repeat=3):
        cube = [
            e(x + i, y + j, z + k, a)
            for a in range(3)
            for i, j, k in itertools.product((0, 1), repeat=3)
            if (i, j, k)[a] == 0
        ]
        hx.append(cube)
        xpos.append((x + 0.5, y + 0.5, z + 0.5))
        for normal in range(3):
            row = []
            for a in range(3):
                if a != normal:
                    d = _unit(a)
                    row += [e(x, y, z, a), e(x - d[0], y - d[1], z - d[2], a)]
            hz.append(row)
            zpos.append((x, y, z))
    return _build("xcube", L, _edge_pos(L), hx, np.array(xpos, float), hz, np.array(zpos, float), 6 * L - 3)


def checkerboard(L: int) -> CSSCode:
    """Checkerboard code (Vijay, Haah, Fu, arXiv:1603.04442, Table I and App. B): n = L^3 vertex qubits, L even.

    On every cube with x + y + z even, one X-check and one Z-check on its eight corners, so ``hx`` = ``hz``
    (self-dual). k = 6L - 6 (Shirley, Slagle, Chen, arXiv:1806.08633, Eq. (3)).
    """
    if L % 2:
        raise ValueError("the checkerboard code needs even L")
    rows, cpos = [], []
    for x, y, z in itertools.product(range(L), repeat=3):
        if (x + y + z) % 2 == 0:
            rows.append([_vid(L, x + i, y + j, z + k) for i, j, k in itertools.product((0, 1), repeat=3)])
            cpos.append((x + 0.5, y + 0.5, z + 0.5))
    cp = np.array(cpos, float)
    return _build("checkerboard", L, _sites(L), rows, cp, rows, cp, 6 * L - 6)


def haah_k(L: int) -> int:
    """k(L) of Haah's cubic code 1 on an L^3 torus, from Haah, arXiv:1101.1962, Table 2 (checked there for
    2 <= L <= 200): k = 2[1 - 2 q_2 + 2^(r+1) (q_2 + 12 q_15 + 60 q_63)], where q_d = 1 if d divides L (else 0)
    and 2^r is the largest power of 2 dividing L. At L = 2^m this is 4L - 2."""
    q2, q15, q63 = int(L % 2 == 0), int(L % 15 == 0), int(L % 63 == 0)
    r = 0
    while L % (2 ** (r + 1)) == 0:
        r += 1
    return 2 * (1 - 2 * q2 + 2 ** (r + 1) * (q2 + 12 * q15 + 60 * q63))


def haah(L: int) -> CSSCode:
    """Haah's cubic code 1 (Haah, arXiv:1101.1962): two qubits per site, n = 2L^3; one X- and one Z-check per cube.

    Here the Z-check at r acts on qubit 1 at r + {0, x, y, z} and on qubit 2 at r + {0, x+y, y+z, z+x}; the X-check
    is its spatial inversion with the two qubits exchanged, anchored at r + (1, 1, 1) so both checks sit on the
    same cube. In Haah's convention (arXiv:1101.1962, Table I; polynomial form in arXiv:1204.1063, Example 7) the
    r + {0, x, y, z} term is X-type, so this builder is Haah's code with X and Z exchanged. That exchange is the
    code's own X-Z duality (inversion with the two qubits swapped), so k and all erasure statistics are unchanged.
    k is given by :func:`haah_k` (4L - 2 at L = 2^m).
    """

    def q(x: int, y: int, z: int, which: int) -> int:
        return 2 * _vid(L, x, y, z) + which

    f = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)]
    g = [(0, 0, 0), (1, 1, 0), (0, 1, 1), (1, 0, 1)]
    hx, hz, cpos = [], [], []
    for x, y, z in itertools.product(range(L), repeat=3):
        hz.append([q(x + a, y + b, z + c, 0) for a, b, c in f] + [q(x + a, y + b, z + c, 1) for a, b, c in g])
        X, Y, Z = x + 1, y + 1, z + 1
        hx.append([q(X - a, Y - b, Z - c, 0) for a, b, c in g] + [q(X - a, Y - b, Z - c, 1) for a, b, c in f])
        cpos.append((x + 0.5, y + 0.5, z + 0.5))
    cp = np.array(cpos, float)
    return _build("haah", L, np.repeat(_sites(L), 2, axis=0), hx, cp, hz, cp, haah_k(L))


def toric3d(L: int) -> CSSCode:
    """3D toric code (Castelnovo, Chamon, arXiv:0804.3591, Eqs. (2.1)-(2.4)): qubits on the n = 3L^3 edges.

    Here ``hx`` holds the vertex stars (X on the 6 edges at a vertex, L^3 checks) and ``hz`` the plaquettes
    (Z on 4 edges, 3L^3 checks), so Z-type logical operators are non-contractible loops of edges and erasure
    loses them at the bond percolation threshold of the cubic lattice. rank H_X|_E = L^3 - (number of clusters of
    the graph with all vertices and the edges E). k = 3, the first Betti number of the 3-torus.
    """
    e = _edge_index(L)
    hx, hz, xpos, zpos = [], [], [], []
    for x, y, z in itertools.product(range(L), repeat=3):
        star = []
        for a in range(3):
            d = _unit(a)
            star += [e(x, y, z, a), e(x - d[0], y - d[1], z - d[2], a)]
        hx.append(star)
        xpos.append((x, y, z))
        for normal in range(3):
            a, b = [t for t in range(3) if t != normal]
            da, db = _unit(a), _unit(b)
            hz.append(
                [
                    e(x, y, z, a),
                    e(x, y, z, b),
                    e(x + db[0], y + db[1], z + db[2], a),
                    e(x + da[0], y + da[1], z + da[2], b),
                ]
            )
            p = [x + 0.5 * (normal != 0), y + 0.5 * (normal != 1), z + 0.5 * (normal != 2)]
            zpos.append(tuple(p))
    return _build("toric3d", L, _edge_pos(L), hx, np.array(xpos, float), hz, np.array(zpos, float), 3)


def toric_layers(L: int) -> CSSCode:
    """L decoupled 2D toric codes (Kitaev, arXiv:quant-ph/9707021), each on an L x L torus, stacked along z.

    n = 2L^3 qubits on the in-plane edges; ``hx`` = vertex stars, ``hz`` = plaquettes (self-dual up to a
    lattice translation). k = 2L, two per layer. Each layer loses its logical qubits at the 2D bond percolation
    threshold 1/2, independently of the others.
    """

    def e(layer: int, a: int, x: int, y: int) -> int:
        return ((layer * 2 + a) * L + x % L) * L + y % L

    n = 2 * L**3
    qpos = np.zeros((n, 3))
    hx, hz, xpos, zpos = [], [], [], []
    for layer, x, y in itertools.product(range(L), repeat=3):
        qpos[e(layer, 0, x, y)] = (x + 0.5, y, layer)
        qpos[e(layer, 1, x, y)] = (x, y + 0.5, layer)
        hx.append([e(layer, 0, x, y), e(layer, 1, x, y), e(layer, 0, x - 1, y), e(layer, 1, x, y - 1)])
        xpos.append((x, y, layer))
        hz.append([e(layer, 0, x, y), e(layer, 1, x, y), e(layer, 0, x, y + 1), e(layer, 1, x + 1, y)])
        zpos.append((x + 0.5, y + 0.5, layer))
    return _build("toric_layers", L, qpos, hx, np.array(xpos, float), hz, np.array(zpos, float), 2 * L)


CODES: dict[str, Callable[[int], CSSCode]] = {
    "xcube": xcube,
    "checkerboard": checkerboard,
    "haah": haah,
    "toric3d": toric3d,
    "toric_layers": toric_layers,
}
"""Builders by name."""
