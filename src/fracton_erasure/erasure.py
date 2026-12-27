"""Lost logical qubits along a random order of erasures.

For a CSS code and a set E of erased qubits, the number of independent Z-type logical operators supported on E
(Delfosse and Zemor, arXiv:1205.7036, Lemmas 3.2, 3.3, 3.6, in CSS form) is

    k_lost(E) = |E| - rank H_X|_E - rank H_Z + rank H_Z|_{E^c},                                   (1)

where H|_E keeps the columns of H in E. The X sector is counted separately.

Erasing the qubits one at a time in a fixed order gives nested sets E_N (the first N qubits of the order). One
Gaussian elimination over the order gives ``rank H_X|_{E_N}`` for every N, and one over the reversed order gives
``rank H_Z|_{E_N^c}`` for every N, so the whole curve k_lost(E_N), N = 0, ..., n, costs two eliminations.

The two eliminations also give the rates: ``a[N] = 1`` if erasing qubit ``order[N]`` raises rank H_X|_E (it adds an
independent constraint on the erased set), ``b[N] = 1`` if it lowers rank H_Z|_{E^c} (it removes one on the clean
set), and k_lost(E_{N+1}) - k_lost(E_N) = 1 - a[N] - b[N] is always 0 or 1.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .codes import CSSCode
from .gf2 import columns_as_ints, prefix_ranks, rank


@dataclass(frozen=True)
class LossCurve:
    """Result of :func:`loss_curve` for one erasure order.

    Attributes:
        order: int array (n,), the order in which qubits are erased; E_N = order[:N].
        a: uint8 array (n,); a[N] = 1 iff erasing order[N] raises rank H_X|_{E_N}.
        b: uint8 array (n,); b[N] = 1 iff erasing order[N] lowers rank H_Z|_{E_N^c}.
        k_lost: int array (n + 1,); k_lost[N] = number of Z-type logical qubits lost with E_N erased, Eq. (1).
        k: number of logical qubits of the code.
    """

    order: NDArray[np.int64]
    a: NDArray[np.uint8]
    b: NDArray[np.uint8]
    k_lost: NDArray[np.int64]
    k: int

    @property
    def n(self) -> int:
        """Number of qubits."""
        return int(self.order.shape[0])


def loss_curve(code: CSSCode, order: Sequence[int] | NDArray[np.integer]) -> LossCurve:
    """The whole curve k_lost(E_N), N = 0, ..., n, for one erasure order, from two incremental eliminations.

    Args:
        code: the CSS code.
        order: a permutation of ``range(code.n)``; qubit ``order[N]`` is the (N+1)-th to be erased.

    Returns:
        A :class:`LossCurve`. ``k_lost[0] = 0`` and ``k_lost[n] = k``.
    """
    order = np.asarray(order, dtype=np.int64)
    a = prefix_ranks(columns_as_ints(code.hx), order)
    # Reverse pass: column order[N] is independent of order[N+1:] iff removing it lowers rank H_Z|_{E^c}.
    b = prefix_ranks(columns_as_ints(code.hz), order[::-1])[::-1].copy()
    steps = 1 - a.astype(np.int64) - b.astype(np.int64)
    k_lost = np.concatenate([[0], np.cumsum(steps)])
    k = int(k_lost[-1])
    return LossCurve(order, a, b, k_lost, k)


def random_loss_curve(code: CSSCode, rng: np.random.Generator) -> LossCurve:
    """:func:`loss_curve` for a uniformly random erasure order drawn from ``rng``."""
    return loss_curve(code, rng.permutation(code.n))


def k_lost_direct(code: CSSCode, erased: NDArray[np.bool_]) -> int:
    """Eq. (1) for one erased set given as a boolean mask of length n (four separate ranks; for checks)."""
    e = np.asarray(erased, bool)
    return int(e.sum()) - rank(code.hx[:, e]) - rank(code.hz) + rank(code.hz[:, ~e])


def loss_points(k_lost: NDArray[np.integer], k: int, fractions: Sequence[float]) -> list[int]:
    """N_f = min{N : k_lost[N] >= ceil(f k)} for each f in ``fractions``.

    ``k_lost`` is a non-decreasing curve with unit steps, so N_f is well defined for 0 < f <= 1.
    """
    out = []
    for f in fractions:
        target = math.ceil(f * k)
        out.append(int(np.searchsorted(k_lost, target, side="left")))
    return out


def ramp(curve: LossCurve) -> tuple[float, float]:
    """Legacy inverse rate and window for one sample (1/r and delta p in Eq. 2).

    R = (N_{3/4} - N_{1/4}) / (k/2) is the number of erased qubits per lost logical qubit in the middle of the
    loss, and W = (N_{3/4} - N_{1/4}) / n is the loss window in erased fraction.

    Returns:
        (R, W).
    """
    n1, n3 = loss_points(curve.k_lost, curve.k, [0.25, 0.75])
    return (n3 - n1) / (curve.k / 2), (n3 - n1) / curve.n


def half_loss_threshold(curves: Sequence[LossCurve]) -> float:
    """Erased fraction p_c at which the sample-averaged k_lost/k crosses 1/2 (linear interpolation in N).

    All curves must come from the same code (same n). p = N/n; at large n this is the same as erasing each qubit
    independently with probability p.
    """
    mean = np.mean([c.k_lost / c.k for c in curves], axis=0)
    n = curves[0].n
    j = int(np.searchsorted(mean, 0.5, side="left"))
    if j == 0:
        return 0.0
    lo, hi = mean[j - 1], mean[j]
    frac = (0.5 - lo) / (hi - lo) if hi > lo else 0.0
    return (j - 1 + frac) / n


def x_type_loss(code: CSSCode, curve_of_complement: LossCurve) -> NDArray[np.int64]:
    """X-type lost logical qubits along an order, from the Z-type curve of the reversed order.

    k^X_lost(E) = k - k_lost(E^c) (Haah and Preskill, arXiv:1011.3529, Lemma 2 in CSS form). If
    ``curve_of_complement`` is the loss curve of ``order[::-1]``, then the clean set after erasing order[:N] is
    its first n - N qubits, and the returned array (n + 1,) is k^X_lost(E_N) for the original order.
    """
    c = curve_of_complement
    return c.k - c.k_lost[::-1]


def rate_step(curves: Sequence[LossCurve], delta: float, center_fraction: float = 0.1) -> tuple[float, float, float]:
    """Drop of the rate a where the loss window opens (Supplemental Material).

    Each sample is centred on its own N_{f} with f = ``center_fraction`` (a loss event, not a feature of a). The
    gap is mean(a) over erased qubits [x0 - 2 delta, x0 - delta) minus mean(a) over [x0 + delta, x0 + 2 delta),
    with x0 the midpoint of the steepest descent of the sample-averaged, centred profile of a, located by fitting
    an error-function step. The paper uses delta = 0.5 n / L^2 erased qubits.

    Returns:
        (gap, standard error over samples, x0).
    """
    from scipy.optimize import curve_fit
    from scipy.special import erf

    n = curves[0].n
    half = int(max(4 * delta, 1)) + 1
    rows = []
    for c in curves:
        (c0,) = loss_points(c.k_lost, c.k, [center_fraction])
        idx = np.arange(c0 - half, c0 + half)
        ok = (idx >= 0) & (idx < n)
        row = np.full(2 * half, np.nan)
        row[ok] = c.a[idx[ok]]
        rows.append(row)
    prof = np.array(rows)
    x = np.arange(-half, half, dtype=float)
    mean = np.nanmean(prof, axis=0)

    def step(t: NDArray[np.float64], hi: float, lo: float, t0: float, w: float) -> NDArray[np.float64]:
        return lo + 0.5 * (hi - lo) * (1 - erf((t - t0) / (abs(w) + 1e-9)))

    try:
        (_, _, x0, _), _ = curve_fit(
            step, x, mean, p0=(mean[: half // 2].mean(), mean[-half // 2 :].mean(), 0.0, delta / 2), maxfev=20000
        )
    except RuntimeError:
        x0 = 0.0
    d = int(round(delta))
    i0 = int(round(x0)) + half
    before = np.nanmean(prof[:, max(i0 - 2 * d, 0) : max(i0 - d, 1)], axis=1)
    after = np.nanmean(prof[:, i0 + d : i0 + 2 * d], axis=1)
    g = before - after
    return float(np.nanmean(g)), float(np.nanstd(g) / np.sqrt(np.isfinite(g).sum())), float(x0)


def loss_rate(curves: Sequence[LossCurve]) -> float:
    """Eq. (2) using the mean interquartile width at fixed n and k."""
    if not curves or len({(c.n, c.k) for c in curves}) != 1 or curves[0].k < 2:
        raise ValueError("Expected samples at fixed n and k with k >= 2")
    return 1.0 / float(np.mean([ramp(c)[0] for c in curves]))


def first_loss_gap(code: CSSCode, curve: LossCurve) -> float:
    """Gap in units of k/n. Either sector can reach each milestone first."""
    x = x_type_loss(code, loss_curve(code, curve.order[::-1]))
    first, half = np.searchsorted(np.maximum(x, curve.k_lost), [1, (curve.k + 1) // 2])
    return float(half - first) / curve.k


def entropy_bits(code: CSSCode, curve: LossCurve) -> NDArray[np.int64]:
    """Ground-state entropy in bits at N = 0,...,n, including redundant check spins."""
    return code.hx.shape[0] - np.r_[0, np.cumsum(curve.a, dtype=np.int64)]
