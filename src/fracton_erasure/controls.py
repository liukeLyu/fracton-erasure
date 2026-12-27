"""Open-boundary test (Fig. 3) and shallow circuits on toric-code layers (Table S1)."""

from dataclasses import dataclass, replace

import numpy as np
import scipy.sparse as sp
from numpy.typing import NDArray

from .codes import CODES, CSSCode, toric_layers
from .gf2 import _insert, columns_as_ints, reduce


@dataclass
class BoundaryBox:
    """Columns for free and pinned surfaces, with indices of the central half."""

    free: list[int]
    fixed: list[int]
    core: NDArray[np.int64]

    def measure(self, p: float, uniforms: NDArray[np.float64]) -> tuple[float, float]:
        """Estimate F_B and W_B from one uniform draw per coupling. Reuse draws across p."""
        if not 0 <= p < 1 or uniforms.shape != (len(self.free),):
            raise ValueError("Expected 0 <= p < 1 and one draw per coupling")
        present = uniforms < p
        active = np.flatnonzero(present)
        tests = self.core[~present[self.core]]

        def estimate(columns: list[int]) -> float:
            basis: dict[int, int] = {}
            for q in active:
                _insert(basis, columns[q])
            count = sum(bool(reduce(basis, columns[q])) for q in tests)
            # Each test is included with probability 1-p.
            return count / ((1 - p) * len(self.core))

        return estimate(self.free), estimate(self.fixed)


def boundary_box(name: str, side: int) -> BoundaryBox:
    """Cut a cube out of a padded lattice. Pin spins touching couplings outside the cube."""
    if side <= 0 or side % 4:
        raise ValueError("Box side must be a positive multiple of four")
    code = CODES[name](side + 2)
    pos = np.floor(code.qubit_pos).astype(int)
    sites = np.flatnonzero(np.all((pos >= 1) & (pos <= side), axis=1))
    core = np.flatnonzero(np.all((pos[sites] > side // 4) & (pos[sites] <= side - side // 4), axis=1))
    h = code.hx[:, sites].tocsr()
    weight = np.diff(h.indptr)
    free = columns_as_ints(h[weight > 0])
    fixed = columns_as_ints(h[weight == np.diff(code.hx.indptr)])
    return BoundaryBox(free, fixed, core)


def cnot_layers(L: int, depth: int, rng: np.random.Generator) -> CSSCode:
    """Pair adjacent layers on alternating bonds. Apply a random-direction CNOT with probability 1/2."""
    if L < 2 or L % 2 or depth < 0:
        raise ValueError("Expected even L >= 2 and nonnegative depth")
    code = toric_layers(L)
    x, y, z = code.qubit_pos.T
    layers = np.lexsort((y, x, z)).reshape(L, -1)
    hx, hz = code.hx, code.hz
    for t in range(depth):
        left = np.arange(t % 2, L, 2)
        a, b = layers[left].ravel(), layers[(left + 1) % L].ravel()
        draw = rng.integers(4, size=a.size)
        c = np.where(draw == 0, a, b)[draw < 2]
        target = np.where(draw == 0, b, a)[draw < 2]
        gates = sp.csr_matrix((np.ones(len(c), dtype=np.uint8), (c, target)), shape=(code.n, code.n))
        # X spreads from control to target, Z from target to control.
        hx, hz = hx + hx @ gates, hz + hz @ gates.T
        for h in (hx, hz):
            h.data %= 2
            h.eliminate_zeros()
    return replace(code, name=f"cnot_depth_{depth}", hx=hx, hz=hz)
