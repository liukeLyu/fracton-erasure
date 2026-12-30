"""Redraw the three main figures and Fig. S1 from the accompanying numeric arrays."""

from itertools import product
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.patches import Polygon, Rectangle
from numpy.typing import NDArray

from fracton_erasure import cascade_drops

HERE = Path(__file__).resolve().parent
MATCHED = HERE / "fig1.npz"
RED, PURPLE, GOLD = "#b2182b", "#762a83", "#bf8500"
BLUES = ["#2166ac", "#4393c3", "#92c5de"]
BLUE = BLUES[0]
TEAL = "#00856A"


def erasure_sketch(ax: Axes) -> None:
    """X-cube qubits sit at edge midpoints on the three visible faces."""
    cube = ax.inset_axes([0.0165, 0.383, 0.175, 0.35])
    cube.set(xlim=(-1.07, 1.07), ylim=(-1.16, 1.16), aspect="equal")
    cube.axis("off")
    projection = np.array([[-0.57, 0.25], [0.43, 0.32], [0, -0.59]])

    def xy(point):
        return (np.asarray(point) - 1) @ projection

    edges = set()
    for i, shade in enumerate(["#eaf0f5", "#f6f8fa", "white"]):
        u, v = np.delete(np.eye(3, dtype=int), i, axis=0)
        corners = [xy(a * u + b * v) for a, b in [(0, 0), (2, 0), (2, 2), (0, 2)]]
        cube.add_patch(Polygon(corners, fc=shade, ec="none"))
        for a, b in product(range(2), range(3)):
            for m, n in [(u, v), (v, u)]:
                p = a * m + b * n
                edges.add((tuple(p), tuple(p + m)))
    erased = {1, 5, 8, 11, 14, 18, 21, 25, 29}
    for j, (p, q) in enumerate(sorted(edges)):
        x, y = xy(p), xy(q)
        cube.plot(*np.stack((x, y)).T, lw=0.48, color="#82909e", zorder=2)
        mid = (x + y) / 2
        if j in erased:
            cube.plot(*mid, "o", ms=3.5, mew=0, color="white", zorder=3)
            cube.plot(*mid, "x", ms=2.7, mew=0.83, color=RED, zorder=4)
        else:
            cube.plot(*mid, "o", ms=1.95, mew=0.22, mec="white", color="#506173", zorder=3)
    ax.text(0.104, 0.793, "X-cube", color=RED, transform=ax.transAxes, ha="center", va="center", fontsize=6.5)
    for y, marker, color, label in [(0.319, "o", "#506173", "intact"), (0.241, "x", RED, "erased")]:
        ax.plot(
            0.04,
            y,
            marker,
            ms=2.9 if marker == "x" else 2.35,
            mew=0.85 if marker == "x" else 0,
            color=color,
            transform=ax.transAxes,
        )
        ax.text(0.063, y, label, fontsize=6.25, ha="left", va="center", transform=ax.transAxes)


def panel_staircases(ax: Axes) -> None:
    """Loss events at integer erasure counts, including both end plateaus."""
    ins = ax.inset_axes([0.783, 0.30, 0.194, 0.40])
    models = [
        ("layers", 2, BLUES[0], "toric-code layers"),
        ("xcube", 3, RED, "X-cube"),
        ("checkerboard", 1, TEAL, "checkerboard"),
        ("haah", 2, GOLD, "Haah's code"),
    ]
    with np.load(MATCHED) as data:
        for key, qpc, col, label in models:
            n = qpc * 64**3
            for i, events in enumerate(data[key]):
                k = len(events)
                N = np.r_[0, events, n]
                y = np.r_[np.arange(k + 1) / k, 1.0]
                ax.step(
                    N / n,
                    y,
                    where="post",
                    color=col,
                    lw=1.15 if key in ("checkerboard", "haah") else 0.9,
                    alpha=0.88 if key == "layers" else 1,
                    ls=(0, (3.6, 3.6)) if key == "haah" else "-",
                    label=label if i == 0 else None,
                )
                offset = events - events[(k - 1) // 2]
                x = offset[(offset > 0) & (offset <= 40)]
                row = ["checkerboard", "haah", "xcube", "layers"].index(key) + (1 - i) * 0.215
                ins.hlines(row, 0, 40, color="0.84", lw=0.36, zorder=0)
                ins.scatter(
                    x,
                    np.full(len(x), row),
                    s=(1.5 if key == "layers" else 0.88) ** 2,
                    c=col,
                    edgecolors="none",
                    clip_on=False,
                )
    ins.set(xlim=(0, 40), ylim=(-0.65, 3.55), xticks=[0, 20, 40], yticks=[3, 2, 1, 0])
    ins.set_yticklabels(["layers", "X-cube", "Haah", "checkerboard"])
    for tick, color in zip(ins.get_yticklabels(), [BLUES[0], RED, GOLD, TEAL], strict=True):
        tick.set_color(color)
    ins.spines[["top", "right", "left"]].set_visible(False)
    ins.tick_params(labelsize=6.5, length=2, pad=1)
    zero = ins.get_xticklabels()[0]
    ins.annotate(
        r"$N_{1/2}+$",
        xy=(0.5, 0),
        xycoords=zero,
        xytext=(-2.6, -1.2),
        textcoords="offset points",
        ha="right",
        va="bottom",
        fontsize=6.5,
    )
    ins.set_xlabel(r"erasures $N$", fontsize=6.5, labelpad=0)
    ins.tick_params(axis="y", length=0, pad=2)
    ax.set_xlim(0.25, 0.75)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel(r"erased fraction $p$")
    ax.set_ylabel(r"logicals lost, $k_{\rm lost}/k$")
    for x, y, name, col in [
        (0.489, 0.84, "Haah", GOLD),
        (0.489, 0.755, "checkerboard", TEAL),
        (0.474, 0.23, "toric-code", BLUES[0]),
        (0.474, 0.15, "layers", BLUES[0]),
    ]:
        ax.text(x, y, name, color=col, ha="right", va="center", fontsize=6.5)
    ax.text(0.805, 0.845, r"$L=64$", transform=ax.transAxes, ha="center")
    ax.text(0.03, 0.92, "(a)", transform=ax.transAxes, ha="left")


def panel_rate(ax: Axes) -> None:
    """Convert mean inverse rates and standard errors to rates."""
    codes = [
        ("xcube", "X-cube", RED, "o", 3),
        ("checkerboard", "checkerboard", TEAL, "s", 1),
        ("haah", "Haah's code", GOLD, "D", 2),
        ("layers", "toric-code layers", BLUES[0], "^", 2),
    ]
    with np.load(MATCHED) as data:
        joined, Rj, sej = data["joined"].T
        widths = {key: data[key + "_widths"] for key, *_ in codes}
    for code, lab, c, mk, qpc in codes:
        Ls, R, sR = widths[code].T
        ns = qpc * Ls**3
        ax.plot(ns, 1 / R, color=c, marker=mk, ms=3.5, lw=1, label=lab)
        keep = np.isfinite(sR)
        ax.errorbar(
            ns[keep],
            1 / R[keep],
            yerr=(sR / R**2)[keep],
            fmt="none",
            color=c,
            lw=1,
            capsize=1.5,
        )

    ax.errorbar(
        joined,
        1 / Rj,
        yerr=sej / Rj**2,
        color=PURPLE,
        marker="h",
        ms=3.5,
        lw=1,
        capsize=1.5,
        label="layer codes",
    )
    ns = np.array([700.0, 6.3e5])
    ax.plot(ns, (ns / 1024) ** (-5 / 12) / 13.2, "k:", lw=0.8)
    # label above the toric-code line at small n, where the layer codes lie below it
    xl = 1.6e3
    ax.text(
        0.55 * xl,
        (xl / 1024) ** (-5 / 12) / 13.2 * 1.9,
        r"$\propto n^{-5/12}=L^{-5/4}$",
        fontsize=7,
        ha="left",
        color=BLUES[0],
    )
    ax.axhline(1, color="0.5", lw=0.7, ls="--")
    ax.text(3e5, 1.15, r"$r=1$", fontsize=7, color="0.35", ha="center")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(40, 3e6)
    ax.set_ylim(4e-3, 2.5)
    ax.set_xlabel(r"number of qubits $n$")
    ax.set_ylabel(r"loss rate $r$")
    handles = dict(zip(*ax.get_legend_handles_labels()[::-1], strict=True))
    order = ["toric-code layers", "X-cube", "Haah's code", "checkerboard", "layer codes"]
    ax.legend(
        [handles[key] for key in order],
        order,
        frameon=False,
        loc="center right",
        bbox_to_anchor=(1.0, 0.47),
        handlelength=1.4,
        fontsize=6.5,
        labelspacing=0.25,
        borderaxespad=0.3,
    )
    ax.text(0.97, 0.92, "(b)", transform=ax.transAxes, ha="right")


def fig1() -> None:
    plt.rcParams.update(
        {
            "font.size": 8,
            "axes.labelsize": 8.5,
            "legend.fontsize": 7,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
        }
    )
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.0, 2.02))
    panel_staircases(a1)
    panel_rate(a2)
    fig.tight_layout(pad=0.3, w_pad=1.5)
    erasure_sketch(a1)

    return fig


def binned(
    x: NDArray[np.float64], y: NDArray[np.float64], width: float
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Average y in consecutive bins of the given width in x."""
    idx = np.floor((x - x.min()) / width).astype(int)
    c = np.bincount(idx)
    ok = c > 0
    return (np.bincount(idx, x) / np.maximum(c, 1))[ok], (
        np.bincount(idx, y) / np.maximum(c, 1)
    )[ok]


def fig2():
    with np.load(HERE / "fig2.npz") as data:
        P = dict(data)
    plt.rcParams.update(
        {
            "font.size": 8,
            "axes.labelsize": 8.5,
            "legend.fontsize": 6.5,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
        }
    )
    fig = plt.figure(figsize=(3.4, 3.8))
    a1 = fig.add_axes([0.15, 0.62, 0.825, 0.338])

    # (a) window-averaged rates around the half-loss point
    reds = {32: "#d6604d", 64: "#67001f"}
    for L, c in reds.items():
        k = 6 * L - 3
        xq = P[f"xcube_{L}_mid_xq"] / k
        for key, ls in (("a", "-"), ("b", "--")):
            xb, yb = binned(xq, P[f"xcube_{L}_mid_{key}"], 0.08)
            a1.plot(
                xb,
                yb,
                ls,
                color=c,
                lw=1.1,
                label=f"X-cube, $L={L}$" if key == "a" else None,
            )
    k = 2 * 32
    xq = P["layers_32_mid_xq"] / k
    for key, ls in (("a", "-"), ("b", "--")):
        xb, yb = binned(xq, P[f"layers_32_mid_{key}"], 0.08)
        a1.plot(
            xb,
            yb,
            ls,
            color="#2166ac",
            lw=0.9,
            label="toric-code layers, $L=32$" if key == "a" else None,
        )
    R = P["width"].item()
    xe = -R / 2  # left edge of the loss window, (N - N_1/2)/k = -R/2
    a1.annotate(
        "",
        xy=(xe, 0.12),
        xytext=(xe, 0.585),
        arrowprops={"arrowstyle": "<->", "lw": 0.8, "color": "k"},
    )
    a1.text(xe + 0.08, 0.30, r"$r$", fontsize=8)
    a1.annotate(
        "",
        xy=(-R / 2, -0.035),
        xytext=(R / 2, -0.035),
        arrowprops={"arrowstyle": "<->", "lw": 0.8},
    )
    a1.text(R / 2 + 0.1, -0.05, r"$k/r$", fontsize=8, va="center")
    a1.set_xlim(-2.5, 2.5)
    a1.set_ylim(-0.1, 1.02)
    a1.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    a1.set_xlabel(r"$(N-N_{1/2})/k$")
    a1.set_ylabel("rate per erased qubit")
    leg = a1.legend(
        frameon=False,
        loc="upper left",
        handlelength=1.6,
        ncol=1,
        borderaxespad=0.3,
        labelspacing=0.25,
    )
    a1.add_artist(leg)
    style = [
        a1.plot([], [], "-", color="k", lw=1.0)[0],
        a1.plot([], [], "--", color="k", lw=1.0)[0],
    ]
    a1.legend(
        style,
        [r"rate $a$", r"rate $b$"],
        frameon=False,
        loc="lower left",
        handlelength=2.0,
        borderaxespad=0.3,
        labelspacing=0.25,
        fontsize=7,
    )
    a1.set_title("(a)", loc="left", fontsize=8, pad=2)

    # (b) Single erasures around the largest drop.
    red, grey = "#b2182b", "#474e55"
    left = fig.add_axes([0.15, 0.11, 0.318, 0.35])
    right = fig.add_axes([0.601, 0.11, 0.374, 0.35])
    for ax in (left, right):
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(length=2.2, pad=2, width=0.55, labelsize=7)
    left.set(
        xlim=(-30, 3),
        xticks=[-30, -20, -10, 0],
        ylim=(0, 1.02),
        yticks=[0, 0.25, 0.5, 0.75, 1],
    )
    left.set_ylabel(r"Fluctuating fraction $A$", fontsize=8, labelpad=2)
    left.set_xlabel(r"Erasures $N-N_*$", fontsize=8, labelpad=2)
    left.set_title("(b)", loc="left", fontsize=8, pad=3)
    left.text(-29, 0.86, "3D toric", color=grey, fontsize=6.7)
    left.text(-29, 0.66, "X-cube", color=red, fontsize=6.7)
    left.text(-29, 0.055, "$L=32$", fontsize=6.5)

    for values, col in [(P["toric_trace"], grey), (P["xcube_trace"], red)]:
        j = 29
        drops = -np.diff(values)
        left.step(
            np.arange(len(values)) - j - 1, values, where="post", color=col, lw=1.1
        )
        if col == grey:
            left.plot([0, 0], values[j : j + 2], color=grey, lw=1.9)
            left.text(0, 0.86, f"{drops[j]:.3f}", ha="center", color=grey, fontsize=6.4)
            continue
        left.text(-0.9, 0.21, f"{drops[j]:.2f}", ha="right", color=red, fontsize=6.4)
        for offset, pos in [
            (-18, (-22, 0.36)),
            (-12, (-10, 0.62)),
            (-11, (-4.9, 0.456)),
        ]:
            i = j + offset
            left.annotate(
                f"{drops[i]:.2f}",
                (offset, (values[i] + values[i + 1]) / 2),
                pos,
                ha="center",
                fontsize=6.3,
                color=red,
                arrowprops={
                    "shrinkA": 0,
                    "shrinkB": 0,
                    "arrowstyle": "-",
                    "color": red,
                    "lw": 0.45,
                },
            )

    # (c) Same X-cube erasure order as in (b).
    bits, lost = P["xcube_bits"], P["xcube_lost"]
    p = np.linspace(0, 1, len(lost))
    right.set_title("(c)", loc="left", fontsize=8, pad=3)
    right.set(
        xlim=(0, 0.45),
        ylim=(-0.025, 1.04),
        xticks=[0, 0.1, 0.2, 0.3, 0.4],
        yticks=[0, 0.5, 1],
    )
    right.set_xticklabels(["0", "0.1", "0.2", "0.3", "0.4"])
    right.set_yticklabels(["0", "0.5", "1"])
    right.set_xlabel(r"Erased fraction $p$", fontsize=8, labelpad=2)
    right.set_ylabel("Fraction remaining", fontsize=8, labelpad=1)
    right.spines[["top", "right"]].set_visible(False)
    right.tick_params(length=2.2, pad=2, width=0.55, labelsize=7)
    blue, red = "#2166ac", "#b2182b"
    pc = 0.3562
    right.tick_params(axis="x", labelsize=5.8)
    # Leave space for the threshold label between the two adjacent numeric ticks.
    from matplotlib.transforms import ScaledTranslation

    for label, shift in zip(right.get_xticklabels()[-2:], (-0.65, 1.6), strict=True):
        label.set_transform(
            label.get_transform()
            + ScaledTranslation(shift / 72, 0, fig.dpi_scale_trans)
        )
    right.set_xticks([pc], minor=True)
    right.set_xticklabels([r"$p_c$"], minor=True)
    right.tick_params(
        axis="x", which="minor", length=3.6, width=1.4, labelsize=6.4, pad=0.6
    )
    right.plot(p, 1 - lost / lost[-1], lw=1.25, color=blue)
    right.plot(p, bits / bits[0], lw=1.25, color=red)
    right.text(0.186, 0.88, "Logical qubits", color=blue, ha="center", fontsize=6.8)
    right.text(
        0.171, 0.56, "Entropy", color=red, rotation=-53, ha="center", fontsize=6.8
    )

    # Show the same normalized entropy on a scale that resolves its nonzero value.
    zoom = right.inset_axes([0.142, 0.131, 0.289, 0.246])
    zoom.axvline(pc, color="0.35", lw=0.58, ls=(0, (2.4, 1.8)), zorder=0)
    zoom.plot(p, bits / bits[0], color=red, lw=0.85)
    zoom.set(xlim=(0.34, 0.37), ylim=(0, 0.045), xticks=[pc], yticks=[0, 0.04])
    zoom.set_xticklabels([r"$p_c$"])
    zoom.set_yticklabels(["0", "4%"])
    zoom.tick_params(labelsize=5.4, width=0.45, length=1.6, pad=1)
    for edge in zoom.spines.values():
        edge.set_linewidth(0.5)
    right.annotate(
        "",
        xy=(0.196, 0.174),
        xytext=(0.351, 0.015),
        arrowprops=dict(arrowstyle="->", color="0.25", lw=0.65, mutation_scale=6),
    )
    with np.load(HERE / "table_s2.npz") as samples:
        for code in ("xcube", "checkerboard", "haah"):
            drops = np.array([cascade_drops(row, slice(60, 62)) for row in samples[code]])
            ordered = np.all(np.diff(drops, axis=1) > 0, axis=1).sum()
            print(
                f"Table S2 {code}: {ordered}/{len(drops)} increasing, median drops {np.median(drops, axis=0).round(3)}"
            )
    return fig


def draw_cartoon(a: Axes, fixed: bool) -> None:
    """Show the central plaquette in a section of the box."""
    a.set(xlim=(0, 5), ylim=(0, 5), aspect="equal")
    a.axis("off")
    col = BLUE if fixed else RED
    a.set_title("Fixed surface" if fixed else "Free surface", fontsize=7.3, pad=4, color=col)
    a.title.set_position((0.5, 1.04))
    for i in range(6):
        a.plot([0, 5], [i, i], lw=0.55, color="#c6cdd4")
        a.plot([i, i], [0, 5], lw=0.55, color="#c6cdd4")
    a.add_patch(
        Rectangle((0, 0), 5, 5, fill=False, ls="-" if fixed else (0, (2, 2)), ec="#354555", lw=0.95)
    )
    a.add_patch(Rectangle((2, 2), 1, 1, fc=col, ec=col, lw=1.2, zorder=3))
    for i in range(6):
        for j in range(6):
            edge = min(i, 5 - i, j, 5 - j) == 0
            focus = i in (2, 3) and j in (2, 3)
            a.plot(
                i,
                j,
                "o",
                ms=4.08 if edge else 3.0,
                mew=0.65,
                mec=col if focus else "#354555" if edge else "#8794a2",
                mfc="#354555" if fixed and edge else "white",
                zorder=4,
            )
    a.text(
        2.5,
        2.5,
        "+" if fixed else "±",
        size=8.5,
        weight="normal",
        color="white",
        ha="center",
        va="center",
        zorder=6,
    )
    for artist in [*a.lines, *a.patches]:
        artist.set_clip_on(False)


def fig3():
    plt.rcParams.update(
        {
            "font.size": 8,
            "axes.linewidth": 0.65,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "pdf.fonttype": 42,
        }
    )
    # Stack the two boundary conditions beside the two data panels.
    width, height = 3.4, 3.12
    fig = plt.figure(figsize=(width, height))
    top, side = height - 0.31, 0.81
    for fixed, y in [(False, top - side - 0.05), (True, top - 2*side - 0.42)]:
        a = fig.add_axes([0.095 / width, y / height, side / width, side / height])
        draw_cartoon(a, fixed)
    x, w = 1.38 / width, 1.90 / width
    b = fig.add_axes([x, 1.725 / height, w, (top - 1.725) / height])
    c = fig.add_axes([x, 0.395 / height, w, 0.86 / height])
    for u, label in [(0.045 / width, "(a)"), (x, "(b)")]:
        fig.text(u, 1 - 0.052 / height, label, va="top", fontsize=8)
    c.set_title("(c)", loc="left", fontsize=8, pad=2)
    c.spines[["top", "right"]].set_visible(False)
    for ax in (b, c):
        ax.tick_params(length=2.2, pad=2, width=0.55, labelsize=7)
    with np.load(HERE / "fig3.npz") as data:
        points = dict(data)
    rows = points["scan"]
    pc = 0.3562
    gap_color = "#e7e3ef"
    b.axvline(pc, lw=0.75, color=".38", ls=":")
    for L, ls in [(24, ":"), (32, "--"), (48, "-")]:
        d = rows[rows[:, 0] == L]
        x = d[:, 1]
        if L == 48:
            b.fill_between(x, d[:, 4], d[:, 3], color=gap_color, zorder=0)
        for i, col in enumerate([RED, BLUE]):
            b.errorbar(
                x,
                d[:, 3 + i],
                yerr=d[:, 6 + i],
                color=col,
                lw=1.1,
                ls=ls,
                elinewidth=0.55,
                marker="o" if L == 48 else None,
                ms=2.2,
                capsize=0.9,
                alpha=1 if L == 48 else (0.85 if L == 32 else 0.72),
            )
        b.plot([], [], ls=ls, color=".2", label=f"{L}", lw=1.1)
    b.set(
        xlim=(0.317, 0.403),
        ylim=(0, 0.86),
        yticks=[0, 0.2, 0.4, 0.6, 0.8],
        xticks=[0.32, 0.34, 0.36, 0.38, 0.40],
    )
    b.set_yticklabels(["0", "0.2", "0.4", "0.6", "0.8"])
    b.tick_params(axis="x", labelsize=6.6)
    b.set_ylabel("Fluctuation probability", fontsize=7.5, labelpad=1)
    b.set_xlabel("Erased fraction $p$", labelpad=2)
    b.legend(
        loc="upper right",
        frameon=False,
        fontsize=6.7,
        handlelength=1.6,
        handletextpad=0.4,
        borderaxespad=0.1,
        labelspacing=0.2,
    )
    b.text(0.36, 0.66, "$F_B$", color=RED, size=8)
    b.text(0.334, 0.19, "$W_B$", color=BLUE, size=8)
    b.text(
        pc,
        0.751,
        "$p_c$",
        ha="center",
        size=7,
        bbox=dict(facecolor="white", edgecolor="none", pad=0.3),
    )
    f_pc, w_pc, gap_pc = d[d[:, 1] == pc, 3:6][0]
    b.annotate(
        "",
        (pc, f_pc),
        (pc, w_pc),
        arrowprops=dict(
            arrowstyle="<->",
            color=".22",
            lw=0.8,
            shrinkA=0,
            shrinkB=0,
            mutation_scale=7,
        ),
    )
    b.text(
        pc,
        (f_pc + w_pc) / 2,
        r"$\Delta_B$",
        size=7.2,
        ha="center",
        va="center",
        bbox=dict(facecolor=gap_color, edgecolor="none", pad=1.1),
        zorder=5,
    )
    for code, label, _p, col, m, r, y in [
        ("haah", "Haah", 0.5, "#c96804", "^", 0.904, 1.025),
        ("checkerboard", "Checkerboard", 0.5, "#762a83", "s", 0.871, 0.745),
        ("xcube", "X-cube", pc, RED, "o", 0.458, 0.585),
        ("layers", "Toric layers", 0.5, BLUE, "D", 0.00564, 0.135),
    ]:
        x, z, e = points[code].T
        if code == "xcube":
            assert np.isclose(z[-1], gap_pc)
        c.plot(x, z, color=col, lw=0.65, alpha=0.32)
        c.errorbar(
            x,
            z,
            yerr=e,
            color=col,
            marker=m,
            ms=3.2,
            ls="none",
            capsize=1.5,
            elinewidth=0.7,
        )
        c.plot([8, 48], [r, r], ls="--", lw=0.92, color=col)
        c.text(48, y, label, color=col, size=6.9, va="center", ha="right")
    c.set(
        xlim=(6, 50),
        ylim=(-0.055, 1.115),
        xticks=[8, 16, 24, 32, 48],
        yticks=[0, 0.5, 1],
    )
    c.set_yticklabels(["0", "0.5", "1"])
    c.set_xlabel("Box size $L$", labelpad=2)
    c.set_ylabel(r"Gap $\Delta_B$", fontsize=8, labelpad=1)

    return fig


CODES = [
    ("xcube", "X-cube", "#b2182b", "o"),
    ("checkerboard", "checkerboard", "#762a83", "s"),
    ("haah", "Haah's code", "#e08214", "D"),
    ("tcstack", "toric-code layers", "#2166ac", "^"),
]


def figS1():
    with np.load(HERE / "figS1.npz") as data:
        d = dict(data)
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.labelsize": 11,
            "legend.fontsize": 9,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
        }
    )
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.6, 2.9))
    for key, lab, c, mk in CODES:
        L, gap, se, gnk, nk = d[key].T
        a1.errorbar(
            L, gap, yerr=se, color=c, marker=mk, ms=4.5, lw=1.3, capsize=2, label=lab
        )
        a2.errorbar(L, gnk, yerr=se * nk, color=c, marker=mk, ms=4.5, lw=1.3, capsize=2)
    Lg = np.array([8.0, 64.0])
    a1.plot(Lg, 0.07 * (Lg / 8) ** -2, "k--", lw=0.6)
    for a in (a1, a2):
        a.set_xscale("log")
        a.set_yscale("log")
        a.set_xlabel(r"$L$")
        a.set_xticks([8, 16, 32, 64])
        a.set_xticklabels(["8", "16", "32", "64"])
        a.minorticks_off()
    a1.set_ylabel(r"$p_{1/2}-p_{\rm first}$")
    a2.set_ylabel(r"$(p_{1/2}-p_{\rm first})\,n/k$")
    a2.axhline(1, color="0.5", lw=0.6, ls=":")
    a1.set_ylim(5e-4, 0.3)
    a2.set_ylim(0.4, 2000)
    a2.legend(
        *a1.get_legend_handles_labels(),
        frameon=False,
        loc="upper left",
        handlelength=1.2,
        borderaxespad=0.2,
        labelspacing=0.3,
        fontsize=9,
    )
    a1.text(0.95, 0.9, "(a)", transform=a1.transAxes, ha="right")
    a2.text(0.95, 0.9, "(b)", transform=a2.transAxes, ha="right")
    fig.tight_layout(pad=0.25, w_pad=0.6)

    return fig


if __name__ == "__main__":
    matplotlib.use("Agg")
    for draw in (fig1, fig2, fig3, figS1):
        with plt.rc_context():
            figure = draw()
            figure.savefig(HERE / f"{draw.__name__}.pdf")
            plt.close(figure)
