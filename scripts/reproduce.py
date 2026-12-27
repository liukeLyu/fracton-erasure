"""Run small, seeded versions of the paper's measurements. Use --samples to vary statistics."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import numpy as np

import fracton_erasure as fe

MODELS = ("xcube", "checkerboard", "haah", "toric_layers")
RESULTS = ("rate", "threshold", "rate_jump", "cascade", "entropy", "first_loss", "boundary", "cnot")
ALIASES = {"ramp": "rate", "single": "cascade"}


@lru_cache(maxsize=1)
def model(name, L):
    return fe.CODES[name](L)


@lru_cache(maxsize=1)
def box(name, L):
    return fe.boundary_box(name, L)


def sample(task):
    result, name, L, i = task
    if result == "boundary":
        geom = box(name, L)
        u = np.random.default_rng(940000000 + 1000 * L + i).random(len(geom.free))
        return geom.measure(0.3562 if name == "xcube" else 0.5, u)
    rng = np.random.default_rng([L, i])
    code = fe.cnot_layers(L, name, rng) if result == "cnot" else model(name, L)
    curve = fe.random_loss_curve(code, rng)
    if result == "first_loss":
        return fe.first_loss_gap(code, curve)
    if result == "entropy":
        first = np.searchsorted(curve.k_lost, 1)
        bits = fe.entropy_bits(code, curve)
        return bits[first - 1] / bits[0]
    if result == "cascade":
        if name == "xcube":
            center = fe.loss_points(curve.k_lost, curve.k, [0.1])[0]
            return fe.cascade_shares(fe.conditional_rate_curve(code, curve.order, center - 300, center + 300))
        # Use the middle half of the order, with margins for the plateau estimates.
        a = fe.conditional_rate_curve(code, curve.order, 0, curve.n - 1)
        return fe.cascade_shares(a, slice(curve.n // 4, 3 * curve.n // 4))
    return curve


def report(result, L, rows):
    if result in ("rate", "cnot"):
        return f"r = {fe.loss_rate(rows):.5f}"
    if result == "threshold":
        return f"half-loss p = {fe.half_loss_threshold(rows):.5f}"
    if result == "rate_jump":
        gap, se, _ = fe.rate_step(rows, 0.5 * rows[0].n / L**2)
        return f"jump in a = {gap:.4f} +/- {se:.4f}"
    if result == "cascade":
        ordered = np.all(np.diff(rows, axis=1) > 0, axis=1).sum()
        return f"median shares {np.median(rows, axis=0).round(3)}, increasing in {ordered}/{len(rows)}"
    if result == "entropy":
        return f"median entropy remaining before first Z loss = {np.median(rows):.2%}"
    if result == "first_loss":
        return f"gap in units of k/n: mean {np.mean(rows):.3f}, median {np.median(rows):.3f}"
    free, fixed = np.mean(rows, axis=0)
    return f"F = {free:.4f}, W = {fixed:.4f}, gap = {free - fixed:.4f}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", nargs="*", help="default: " + " ".join(RESULTS))
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--samples", type=int, default=16)
    parser.add_argument("--size", type=int, help="override the default sizes with one power of two >= 8")
    args = parser.parse_args()
    if args.size is not None and (args.size < 8 or args.size & (args.size - 1)):
        parser.error("use a power of two >= 8")
    results = [ALIASES.get(r, r) for r in args.results] or RESULTS
    if set(results) - set(RESULTS) or min(args.workers, args.samples) < 1:
        parser.error("choose listed results and positive worker and sample counts")
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for result in results:
            names = {
                "threshold": ("xcube", "toric3d"),
                "entropy": ("xcube",),
                "cascade": MODELS[:3],
                "rate_jump": MODELS[:3],
                "cnot": (2, 4),
            }.get(result, MODELS)
            for name in names:
                sizes = (8, 16) if result in ("rate", "cnot", "boundary") else (8,)
                if result == "cascade":
                    sizes = (16,) if name == "xcube" else (8,)
                for L in (args.size,) if args.size else sizes:
                    label = f"depth {name}" if result == "cnot" else name
                    print(f"{result}  {label}  L={L}", end="  ", flush=True)
                    rows = list(pool.map(sample, [(result, name, L, i) for i in range(args.samples)]))
                    print(report(result, L, rows), flush=True)


if __name__ == "__main__":
    main()
