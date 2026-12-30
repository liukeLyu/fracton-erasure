"""Exact fluctuating fraction A(E): the fraction of clean qubits whose erasure would add a new constraint.

Given an erased set E, a clean qubit q has a_q = 1 if its column h_q of H_X is outside the span of the columns of
H_X|_E. The conditional rate is A(E) = #{clean q : a_q = 1} / |E^c|, the expectation of the next a given E.
This is the mean ground-state variance of the corresponding spin products on clean qubits.

Method. Keep a basis y_1, y_2, ... of the left kernel of H_X|_E, i.e. of the vectors y over the X-checks with
y . h_e = 0 for every erased e. (In the spin language of the paper these are the spin flips that leave every
erased plaquette satisfied, so the kernel has dimension log2 of the ground-state degeneracy.) A clean column h_q is
in the span of the erased columns iff y_i . h_q = 0 for every i, so a_q = 1 iff its syndrome
s_q = (y_1 . h_q, y_2 . h_q, ...) is nonzero. Erasing q with s_q != 0 removes one kernel direction: pick a basis
vector y_p with y_p . h_q = 1, add it to the other y_i with y_i . h_q = 1, and drop it. Every syndrome then changes
by s_q if its bit p was set, so A at every N of a window costs one pass over the clean qubits per erasure.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import scipy.sparse as sp
from numpy.typing import NDArray

from .codes import CSSCode


class KernelTracker:
    """Left kernel of H_X|_E, updated as qubits are erased one at a time.

    Bit-packed storage (Python integers): ``Y[i]`` is kernel vector i as a set of X-checks, and ``K[c]`` is check
    c's column of the kernel basis, i.e. bit i of ``K[c]`` is y_i[c]. Labels i start as the check indices (E empty,
    kernel = everything, y_i = unit vector on check i) and stay fixed; a label is dropped when its vector leaves
    the basis.
    """

    def __init__(self, h: sp.spmatrix) -> None:
        """Start from E = empty for the check matrix ``h`` of shape (m, n) (rows = checks, columns = qubits)."""
        csc = sp.csc_matrix(h, dtype=np.int64)
        csc.sum_duplicates()
        self.n: int = int(csc.shape[1])
        self.m: int = int(csc.shape[0])
        self.checks: list[list[int]] = [
            [
                int(c)
                for c, v in zip(
                    csc.indices[csc.indptr[j] : csc.indptr[j + 1]],
                    csc.data[csc.indptr[j] : csc.indptr[j + 1]],
                    strict=True,
                )
                if v & 1
            ]
            for j in range(self.n)
        ]
        self.K: list[int] = [1 << c for c in range(self.m)]
        self.Y: list[int] = [1 << c for c in range(self.m)]
        self.clean: NDArray[np.bool_] = np.ones(self.n, bool)

    def syndrome(self, q: int) -> int:
        """Bit-packed (y_i . h_q)_i; zero iff column q is in the span of the erased columns."""
        s = 0
        for c in self.checks[q]:
            s ^= self.K[c]
        return s

    def _pivot(self, s: int) -> int:
        """Label in s whose kernel vector has the smallest support (keeps the basis sparse)."""
        best, best_w = -1, -1
        t = s
        while t:
            low = t & -t
            i = low.bit_length() - 1
            w = self.Y[i].bit_count()
            if best < 0 or w < best_w:
                best, best_w = i, w
            t ^= low
        return best

    def _remove(self, s: int) -> int:
        """Apply the basis update for an erased column with syndrome s != 0; return the dropped label p."""
        p = self._pivot(s)
        yp = self.Y[p]
        t = yp
        while t:
            low = t & -t
            self.K[low.bit_length() - 1] ^= s
            t ^= low
        t = s ^ (1 << p)
        while t:
            low = t & -t
            self.Y[low.bit_length() - 1] ^= yp
            t ^= low
        self.Y[p] = 0
        return p

    def erase(self, q: int) -> int:
        """Erase clean qubit q; return a_q (1 iff it raised rank H_X|_E)."""
        if not self.clean[q]:
            raise ValueError(f"qubit {q} is already erased")
        self.clean[q] = False
        s = self.syndrome(q)
        if s == 0:
            return 0
        self._remove(s)
        return 1

    def rate(self) -> float:
        """Exact fluctuating fraction A(E) = fraction of clean qubits with a_q = 1."""
        clean = np.flatnonzero(self.clean)
        if clean.size == 0:
            return 0.0
        return sum(self.syndrome(int(q)) != 0 for q in clean) / clean.size


def conditional_rate(code: CSSCode, order: Sequence[int] | NDArray[np.integer], N: int) -> float:
    """Exact A(E_N) for E_N = order[:N]."""
    t = KernelTracker(code.hx)
    for q in order[:N]:
        t.erase(int(q))
    return t.rate()


def conditional_rate_curve(
    code: CSSCode, order: Sequence[int] | NDArray[np.integer], start: int, stop: int
) -> NDArray[np.float64]:
    """Exact A(E_N) for every N in [start, stop] (inclusive), for E_N = order[:N].

    Returns:
        float array of length stop - start + 1.
    """
    order = np.asarray(order, dtype=np.int64)
    t = KernelTracker(code.hx)
    for q in order[:start]:
        t.erase(int(q))
    syn = [t.syndrome(q) if t.clean[q] else 0 for q in range(t.n)]
    out = np.empty(stop - start + 1)
    n_clean = int(t.clean.sum())
    n_active = sum(1 for q in range(t.n) if t.clean[q] and syn[q])
    for j, N in enumerate(range(start, stop + 1)):
        out[j] = n_active / n_clean if n_clean else 0.0
        if N == stop:
            break
        q = int(order[N])
        s = syn[q]
        t.clean[q] = False
        n_clean -= 1
        if s:
            n_active -= 1
            p = t._remove(s)
            bit = 1 << p
            for r in range(t.n):
                v = syn[r]
                if v & bit:
                    v ^= s
                    syn[r] = v
                    if t.clean[r] and not v:
                        n_active -= 1
        syn[q] = 0
    return out


def single_erasure_drops(rates: NDArray[np.float64]) -> NDArray[np.float64]:
    """Drop of A caused by each single erasure: A(E_N) - A(E_{N+1})."""
    return rates[:-1] - rates[1:]


def cascade_drops(rates: NDArray[np.float64], search: slice = slice(None)) -> NDArray[np.float64]:
    """Table S2. Four largest decreases in A within 60 steps of the maximum, in time order."""
    start, stop, step = search.indices(len(rates))
    if step != 1 or stop - start < 2:
        raise ValueError("Expected a contiguous search interval with at least two values")
    j = start + int(np.argmax(single_erasure_drops(rates[search])))
    if j < 60 or j + 62 > len(rates):
        raise ValueError("Insufficient data around the largest drop")
    drops = single_erasure_drops(rates[j - 60 : j + 62])
    return drops[np.sort(np.argsort(drops)[-4:])]


def cascade_shares(rates: NDArray[np.float64], search: slice = slice(None)) -> NDArray[np.float64]:
    """Four largest single-erasure drops in time order, divided by the local jump (legacy statistic).

    Search a contiguous interval of A(E_N) for the largest drop. Supply at least
    60 extra steps on either side of that drop for the two plateau estimates.
    """
    start, stop, step = search.indices(len(rates))
    if step != 1 or stop - start < 2:
        raise ValueError("Expected a contiguous search interval with at least two values")
    j = start + int(np.argmax(single_erasure_drops(rates[search])))
    if j < 60 or j + 62 > len(rates):
        raise ValueError("Insufficient data around the largest drop")
    jump = np.median(rates[j - 60 : j - 15]) - np.median(rates[j + 16 : j + 62])
    if jump <= 0:
        raise ValueError("No positive local jump")
    drops = single_erasure_drops(rates[j - 60 : j + 62])
    indices = np.sort(np.argsort(drops)[-4:])
    return drops[indices] / jump
