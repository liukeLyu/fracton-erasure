"""Recompute the paper's main numbers at sizes that run in minutes, next to the published values.

Usage (from the repository root):
    python scripts/reproduce.py                 # everything, about 5 minutes on 2 cores
    python scripts/reproduce.py ramp threshold  # selected results: ramp, threshold, rate_jump, single, first_loss
    python scripts/reproduce.py --workers 4

Published values are from the paper's main text and Supplemental Material (Sec. "Numerical methods and data").
They were obtained with more samples and larger L; the small sizes here agree within the quoted errors.
"""

from __future__ import annotations

import argparse
import os
import time
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from fracton_erasure import (
    CODES,
    conditional_rate_curve,
    half_loss_threshold,
    loss_curve,
    loss_points,
    ramp,
    random_loss_curve,
    rate_step,
    single_erasure_drops,
    x_type_loss,
)
from fracton_erasure.codes import CSSCode
from fracton_erasure.erasure import LossCurve

WORKERS = 2
_CODE_CACHE: dict[tuple[str, int], CSSCode] = {}


def _code(name: str, L: int) -> CSSCode:
    key = (name, L)
    if key not in _CODE_CACHE:
        _CODE_CACHE.clear()
        _CODE_CACHE[key] = CODES[name](L)
    return _CODE_CACHE[key]


def _seed(name: str, L: int, s: int) -> int:
    """Reproducible seed for sample s of (code, L)."""
    return 10**9 + 10**6 * sorted(CODES).index(name) + 10**3 * L + s


def _ramp_sample(task: tuple[str, int, int]) -> tuple[float, float]:
    name, L, s = task
    return ramp(random_loss_curve(_code(name, L), np.random.default_rng(_seed(name, L, s))))


def _curve_sample(task: tuple[str, int, int]) -> LossCurve:
    """The loss curve of sample s of (code, L)."""
    name, L, s = task
    return random_loss_curve(_code(name, L), np.random.default_rng(_seed(name, L, s)))


def _map(fn: Callable, tasks: list) -> list:
    with ProcessPoolExecutor(max_workers=WORKERS) as ex:
        return list(ex.map(fn, tasks, chunksize=max(1, len(tasks) // (4 * WORKERS))))


def _mean_se(x: list[float] | np.ndarray) -> tuple[float, float]:
    x = np.asarray(x, float)
    return float(x.mean()), float(x.std(ddof=1) / np.sqrt(len(x)))


# ------------------------------------------------------------------------------------------------------------------


def ramp_vs_L() -> None:
    """R, erased qubits per lost logical qubit, vs L (paper Fig. S-ramp and Table S2)."""
    print("\nR = (N_3/4 - N_1/4)/(k/2), mean +- standard error over samples")
    plan = [
        ("xcube", 8, 200, "2.13-2.17 (L=12-40); 2.105 (L=12), 2.140 (L=16), 2.142 (L=24) [Table S3]"),
        ("xcube", 12, 200, "2.105 [Table S3]; 2.15 within 4% for L=12-64"),
        ("xcube", 16, 150, "2.140 [Table S3]"),
        ("checkerboard", 8, 300, "1.11-1.15, flat (L=4-40); 1.15 in main text"),
        ("checkerboard", 16, 200, "1.11-1.15, flat"),
        ("haah", 8, 300, "1.10 (L=8) [Table S2]"),
        ("haah", 16, 400, "1.10 (L=16) [Table S2]"),
        ("toric_layers", 8, 300, "13.2 (L=8) [Table S2]"),
        ("toric_layers", 16, 150, "grows as L^1.25: 13.2 x 2^1.25 = 31 expected"),
    ]
    for name, L, ns, paper in plan:
        t0 = time.time()
        out = _map(_ramp_sample, [(name, L, s) for s in range(ns)])
        m, se = _mean_se([r for r, _ in out])
        print(
            f"  {name:13s} L={L:3d} samples={ns:4d}  R = {m:6.3f} +- {se:.3f}   paper: {paper}   "
            f"({time.time() - t0:.0f} s)",
            flush=True,
        )


def threshold() -> None:
    """X-cube erasure threshold p_c: half-loss point of the sample-averaged k_lost/k (paper: 0.3562 +- 0.0001)."""
    print("\nThreshold p_c = half-loss point of <k_lost>/k")
    plan = [
        ("xcube", 12, 300, "0.3562 +- 0.0001 (flat for L=12-56)"),
        ("xcube", 16, 200, "0.3562 +- 0.0001"),
        ("toric3d", 16, 100, "0.2488 at large L (cubic bond percolation, Lorenz-Ziff 1998)"),
    ]
    for name, L, ns, paper in plan:
        t0 = time.time()
        out = _map(_curve_sample, [(name, L, s) for s in range(ns)])
        pc = half_loss_threshold(out)
        # error bar: jackknife over 10 blocks of samples
        pcs = [half_loss_threshold([c for i, c in enumerate(out) if i % 10 != b]) for b in range(10)]
        err = float(np.sqrt(9 / 10 * np.sum((np.array(pcs) - np.mean(pcs)) ** 2)))
        print(
            f"  {name:13s} L={L:3d} samples={ns:4d}  p_c = {pc:.4f} +- {err:.4f}   paper: {paper}   "
            f"({time.time() - t0:.0f} s)",
            flush=True,
        )


def rate_jump() -> None:
    """Drop of the rate a where the loss window opens, gap at delta = 0.5 n/L^2 (paper Table S3)."""
    print("\nJump of a, window gap at delta = 0.5 n/L^2 (centred on N_0.1)")
    plan = [
        ("xcube", 12, 400, "0.448 +- 0.010 (L=12, 400 samples); 1/R = 0.465"),
        ("xcube", 16, 300, "0.478 +- 0.007 (L=16, 400 samples)"),
        ("checkerboard", 12, 300, "0.87-0.89 (L=12-64); 1/R = 0.87"),
        ("haah", 8, 300, "0.90-0.91 (L=8-64); 1/R = 0.91"),
        ("toric_layers", 16, 200, "0.07 or less, tending to 0 with L (controls)"),
    ]
    for name, L, ns, paper in plan:
        t0 = time.time()
        curves = _map(_curve_sample, [(name, L, s) for s in range(ns)])
        gap, se, _ = rate_step(curves, delta=0.5 * curves[0].n / L**2)
        print(
            f"  {name:13s} L={L:3d} samples={ns:4d}  gap = {gap:.3f} +- {se:.3f}   paper: {paper}   "
            f"({time.time() - t0:.0f} s)",
            flush=True,
        )


def _single_sample(task: tuple[str, int, int]) -> tuple[float, float]:
    """(drop of A across the step, largest single-erasure drop) in one sample, A exact at every N."""
    name, L, s = task
    code = _code(name, L)
    c = random_loss_curve(code, np.random.default_rng(_seed(name, L, s)))
    (n10,) = loss_points(c.k_lost, c.k, [0.1])
    hw = 2 * c.k
    start, stop = max(0, n10 - hw), min(code.n - 1, n10 + hw)
    A = conditional_rate_curve(code, c.order, start, stop)
    d = single_erasure_drops(A)
    i = int(np.argmax(d))
    # plateaus taken locally: above the cascade (which spans ~10 erasures and ends with its largest drop) and
    # inside the window just after it
    before = A[max(0, i - 30) : max(1, i - 15)].mean()
    after = A[i + 3 : i + 10].mean()
    return float(before - after), float(d[i])


def single_erasures() -> None:
    """Single-erasure structure of the drop of the exact conditional rate A (paper Table S5)."""
    print("\nExact conditional rate A: total drop and largest single-erasure drop, per sample (means)")
    plan = [
        ("checkerboard", 8, 200, "drop 0.82, largest 0.371"),
        ("checkerboard", 12, 100, "drop 0.87, largest 0.419"),
        ("haah", 8, 200, "drop 0.91, largest 0.452"),
        ("xcube", 16, 60, "(not in paper; L=24: drop 0.475, largest 0.227)"),
        ("xcube", 24, 16, "drop 0.475, largest 0.227 (200 samples)"),
    ]
    for name, L, ns, paper in plan:
        t0 = time.time()
        out = _map(_single_sample, [(name, L, s) for s in range(ns)])
        dm, dse = _mean_se([o[0] for o in out])
        lm, lse = _mean_se([o[1] for o in out])
        print(
            f"  {name:13s} L={L:3d} samples={ns:4d}  drop = {dm:.3f} +- {dse:.3f}, largest = {lm:.3f} +- {lse:.3f}"
            f"   paper: {paper}   ({time.time() - t0:.0f} s)",
            flush=True,
        )


def _first_loss_sample(task: tuple[str, int, int]) -> float:
    """(N_1/2 - N_first)/k for one sample; N_first counts logical operators of either type."""
    name, L, s = task
    code = _code(name, L)
    order = np.random.default_rng(_seed(name, L, s)).permutation(code.n)
    cz = loss_curve(code, order)
    kx = x_type_loss(code, loss_curve(code, order[::-1]))
    first = int(min(np.argmax(cz.k_lost > 0), np.argmax(kx > 0)))
    (half,) = loss_points(cz.k_lost, cz.k, [0.5])
    return (half - first) / cz.k


def first_loss() -> None:
    """Gap between first lost logical qubit and half loss, in units of k/n (paper Table S6)."""
    print("\nFirst loss vs half loss: (p_1/2 - p_first) in units of k/n, mean +- standard error")
    plan = [
        ("xcube", 8, 100, "2.2"),
        ("xcube", 16, 100, "3.8"),
        ("checkerboard", 8, 200, "0.88 (rerun 0.89)"),
        ("checkerboard", 16, 200, "0.71 (rerun 0.61)"),
        ("haah", 8, 200, "0.62"),
        ("haah", 16, 100, "0.62"),
        ("toric_layers", 8, 100, "9.7"),
        ("toric_layers", 16, 100, "28"),
    ]
    for name, L, ns, paper in plan:
        t0 = time.time()
        m, se = _mean_se(_map(_first_loss_sample, [(name, L, s) for s in range(ns)]))
        print(
            f"  {name:13s} L={L:3d} samples={ns:4d}  gap = {m:.2f} +- {se:.2f} k/n   paper: {paper}   "
            f"({time.time() - t0:.0f} s)",
            flush=True,
        )


RESULTS: dict[str, Callable[[], None]] = {
    "ramp": ramp_vs_L,
    "threshold": threshold,
    "rate_jump": rate_jump,
    "single": single_erasures,
    "first_loss": first_loss,
}


def main() -> None:
    global WORKERS
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results", nargs="*", help=f"which results, from {list(RESULTS)} (default: all)")
    ap.add_argument("--workers", type=int, default=WORKERS)
    args = ap.parse_args()
    unknown = set(args.results) - set(RESULTS)
    if unknown:
        ap.error(f"unknown results {sorted(unknown)}; choose from {list(RESULTS)}")
    WORKERS = args.workers
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    t0 = time.time()
    for name in args.results or list(RESULTS):
        RESULTS[name]()
    print(f"\ntotal {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
