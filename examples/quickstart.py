"""X-cube vs a stack of toric-code layers: collective vs gradual loss of logical qubits under erasure.

Runs in a few seconds. Prints the rate r (logical qubits lost per erasure in the middle of the loss) for each
code at two sizes, and plots one sample curve k_lost/k vs erased fraction for each code (saved as
examples/quickstart.pdf).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from fracton_erasure import ramp, random_loss_curve, toric_layers, xcube


def mean_rate(build: object, L: int, samples: int, seed: int) -> tuple[float, float]:
    """Mean and standard error of r over random erasure orders."""
    code = build(L)
    rng = np.random.default_rng(seed)
    rs = np.array([ramp(random_loss_curve(code, rng))[0] for _ in range(samples)])
    return float(1 / rs.mean()), float(rs.std(ddof=1) / np.sqrt(samples) / rs.mean()**2)


def main() -> None:
    print("r = logical qubits lost per erasure (between 1/4 and 3/4 of k lost)")
    for label, build in (("X-cube", xcube), ("toric-code layers", toric_layers)):
        for L in (6, 10):
            m, se = mean_rate(build, L, samples=40, seed=L)
            print(f"  {label:18s} L = {L:2d}:  r = {m:.4f} +- {se:.4f}")
    print("X-cube: r stays near 0.46 as L grows (collective loss). Layers: r falls with L (one layer at a time).")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(4.5, 3.2))
    for label, build, color in (("X-cube, $L=12$", xcube, "C3"), ("toric-code layers, $L=12$", toric_layers, "C0")):
        code = build(12)
        c = random_loss_curve(code, np.random.default_rng(0))
        p = np.arange(code.n + 1) / code.n
        ax.plot(p, c.k_lost / c.k, color=color, label=f"{label} ($k={c.k}$)")
    ax.axvline(0.5, ls=":", color="gray")
    ax.set_xlabel("erased fraction $p = N/n$")
    ax.set_ylabel(r"$k_{\rm lost}/k$")
    ax.set_xlim(0.25, 0.75)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    out = Path(__file__).with_name("quickstart.pdf")
    fig.savefig(out)
    print(f"one sample curve per code saved to {out}")


if __name__ == "__main__":
    main()
