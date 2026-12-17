"""Linear algebra over GF(2) for sparse check matrices.

Vectors over GF(2) are stored bit-packed as Python integers: bit ``c`` of the integer is entry ``c``. XOR of two
integers is vector addition, done in C on 64-bit words, and an integer only uses as many words as its highest set
bit. This keeps the code short and free of compiled extensions while staying fast enough for codes with
~10^5 qubits.

The central routine is :func:`prefix_ranks`: given the columns of a matrix H and an order of its columns, it returns
in one pass, for every N, whether the N-th column of the order is independent of the columns before it. Its
cumulative sum is ``rank H|_{E_N}`` for all prefixes ``E_N`` of the order at once.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np
import scipy.sparse as sp
from numpy.typing import NDArray


def columns_as_ints(h: sp.spmatrix | NDArray[np.integer]) -> list[int]:
    """Bit-packed columns of a 0/1 matrix.

    Args:
        h: matrix of shape (m, n), sparse or dense; entries are taken mod 2 (repeated sparse entries add mod 2).

    Returns:
        List of length n; entry j is an integer whose bit i is ``h[i, j] mod 2``.
    """
    csc = sp.csc_matrix(h, dtype=np.int64)
    csc.sum_duplicates()
    cols: list[int] = []
    for j in range(csc.shape[1]):
        v = 0
        lo, hi = csc.indptr[j], csc.indptr[j + 1]
        for i, x in zip(csc.indices[lo:hi], csc.data[lo:hi], strict=True):
            if x & 1:
                v ^= 1 << int(i)
        cols.append(v)
    return cols


def _insert(pivots: dict[int, int], v: int) -> int:
    """Reduce ``v`` against an echelon basis keyed by highest set bit; add it if independent.

    Returns 1 if ``v`` was independent (and is now in ``pivots``), else 0.
    """
    while v:
        top = v.bit_length() - 1
        p = pivots.get(top)
        if p is None:
            pivots[top] = v
            return 1
        v ^= p
    return 0


def reduce(pivots: dict[int, int], v: int) -> int:
    """Remainder of ``v`` after reduction by the echelon basis ``pivots`` (0 iff ``v`` is in their span)."""
    while v:
        p = pivots.get(v.bit_length() - 1)
        if p is None:
            return v
        v ^= p
    return 0


def prefix_ranks(cols: Sequence[int], order: Iterable[int]) -> NDArray[np.uint8]:
    """Incremental independence indicators along an order of columns.

    Args:
        cols: bit-packed columns of H (from :func:`columns_as_ints`).
        order: sequence of column indices (typically a permutation of ``range(len(cols))``).

    Returns:
        uint8 array ``ind`` with ``ind[N] = 1`` iff column ``order[N]`` is not in the span of columns
        ``order[:N]``. Hence ``rank H|_{E_N} = ind[:N].sum()`` with ``E_N = order[:N]``.

    One Gaussian elimination, reused for all N: each new column is reduced against the basis built so far.
    """
    order = list(order)
    out = np.zeros(len(order), np.uint8)
    pivots: dict[int, int] = {}
    for N, q in enumerate(order):
        out[N] = _insert(pivots, cols[q])
    return out


def rank(h: sp.spmatrix | NDArray[np.integer]) -> int:
    """GF(2) rank of a 0/1 matrix of shape (m, n) (sparse or dense)."""
    h = sp.csr_matrix(h, dtype=np.int64)
    if h.shape[0] < h.shape[1]:
        h = h.T  # eliminate along the shorter side: fewer bits per packed vector
    cols = columns_as_ints(h)
    return int(prefix_ranks(cols, range(len(cols))).sum())


def rank_dense(a: NDArray[np.integer]) -> int:
    """GF(2) rank by textbook row reduction on a dense uint8 array (an independent check of :func:`rank`)."""
    m = (np.asarray(a) % 2).astype(np.uint8)
    r = 0
    rows, ncols = m.shape
    for c in range(ncols):
        hits = np.nonzero(m[r:, c])[0]
        if hits.size == 0:
            continue
        p = r + hits[0]
        m[[r, p]] = m[[p, r]]
        below = np.nonzero(m[:, c])[0]
        below = below[below != r]
        m[below] ^= m[r]
        r += 1
        if r == rows:
            break
    return r
