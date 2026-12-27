"""Redraw the three main figures and Fig. S1 from the accompanying numeric arrays."""

from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.patches import Rectangle
from numpy.typing import NDArray

from fracton_erasure import cascade_shares

HERE = Path(__file__).resolve().parent
MATCHED = HERE / "fig1.npz"
RED, PURPLE, ORANGE = "#b2182b", "#762a83", "#e08214"
BLUES = ["#2166ac", "#4393c3", "#92c5de"]
BLUE = BLUES[0]
TEAL = "#35978f"


def panel_staircases(ax: Axes) -> None:
    """Loss events at integer erasure counts, including both end plateaus."""
    ins = ax.inset_axes([0.748, 0.18, 0.218, 0.40])
    models = [
        ("layers", 2, BLUES[0], "toric-code layers"),
        ("xcube", 3, RED, "X-cube"),
        ("checkerboard", 1, PURPLE, "checkerboard"),
        ("haah", 2, ORANGE, "Haah's code"),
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
                    lw=1.7 if key == "checkerboard" else 0.9,
                    alpha=0.88,
                    label=label if i == 0 else None,
                )
                offset = events - events[(k - 1) // 2]
                x = offset[(offset > 0) & (offset <= 40)]
                row = ["layers", "xcube", "checkerboard", "haah"].index(key) + (1 - i) * 0.215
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
    ins.set_yticklabels(["Haah", "checkerboard", "X-cube", "layers"])
    for tick, color in zip(ins.get_yticklabels(), [ORANGE, PURPLE, RED, BLUES[0]], strict=False):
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
    hl = dict(zip(*ax.get_legend_handles_labels()[::-1], strict=True))
    order = [lab for key in ("Haah", "checkerboard", "X-cube", "toric-code layers") for lab in hl if key in lab]
    ax.legend(
        [hl[lab] for lab in order],
        order,
        loc="upper right",
        bbox_to_anchor=(0.985, 0.95),
        frameon=False,
        handlelength=1.4,
        fontsize=6.5,
        labelspacing=0.25,
        borderaxespad=0.3,
    )
    ax.text(0.355, 0.85, r"$L=64$", transform=ax.transAxes, ha="center")
    ax.text(0.03, 0.92, "(a)", transform=ax.transAxes, ha="left")


def panel_rate(ax: Axes) -> None:
    """Convert mean inverse rates and standard errors to rates."""
    codes = [
        ("xcube", "X-cube", RED, "o", 3),
        ("checkerboard", "checkerboard", PURPLE, "s", 1),
        ("haah", "Haah's code", ORANGE, "D", 2),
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
        ax.errorbar(ns[keep], 1 / R[keep], yerr=(sR / R**2)[keep], fmt="none", color=c, lw=1, capsize=1.5)

    ax.errorbar(
        joined, 1 / Rj, yerr=sej / Rj**2, color=TEAL, marker="h", ms=3.5, lw=1, capsize=1.5, label="layer codes"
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
    order = ["Haah's code", "checkerboard", "X-cube", "toric-code layers", "layer codes"]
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
        {"font.size": 8, "axes.labelsize": 8.5, "legend.fontsize": 7, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5}
    )
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.0, 2.02))
    panel_staircases(a1)
    panel_rate(a2)
    fig.tight_layout(pad=0.3, w_pad=1.5)

    return fig


def binned(
    x: NDArray[np.float64], y: NDArray[np.float64], width: float
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Average y in consecutive bins of the given width in x."""
    idx = np.floor((x - x.min()) / width).astype(int)
    c = np.bincount(idx)
    ok = c > 0
    return (np.bincount(idx, x) / np.maximum(c, 1))[ok], (np.bincount(idx, y) / np.maximum(c, 1))[ok]


def fig2():
    with np.load(HERE / "fig2.npz") as data:
        P = dict(data)
    plt.rcParams.update(
        {"font.size": 8, "axes.labelsize": 8.5, "legend.fontsize": 6.5, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5}
    )
    fig = plt.figure(figsize=(3.4, 3.8))
    a1 = fig.add_axes([0.17, 0.60, 0.80, 0.36])

    # (a) window-averaged rates around the half-loss point
    reds = {32: "#d6604d", 64: "#67001f"}
    for L, c in reds.items():
        k = 6 * L - 3
        xq = P[f"xcube_{L}_mid_xq"] / k
        for key, ls in (("a", "-"), ("b", "--")):
            xb, yb = binned(xq, P[f"xcube_{L}_mid_{key}"], 0.08)
            a1.plot(xb, yb, ls, color=c, lw=1.1, label=f"X-cube, $L={L}$" if key == "a" else None)
    k = 2 * 32
    xq = P["layers_32_mid_xq"] / k
    for key, ls in (("a", "-"), ("b", "--")):
        xb, yb = binned(xq, P[f"layers_32_mid_{key}"], 0.08)
        a1.plot(xb, yb, ls, color="#2166ac", lw=0.9, label="toric-code layers, $L=32$" if key == "a" else None)
    R = P["width"].item()
    xe = -R / 2  # left edge of the loss window, (N - N_1/2)/k = -R/2
    a1.annotate("", xy=(xe, 0.12), xytext=(xe, 0.585), arrowprops={"arrowstyle": "<->", "lw": 0.8, "color": "k"})
    a1.text(xe + 0.08, 0.30, r"$r$", fontsize=8)
    a1.annotate("", xy=(-R / 2, -0.035), xytext=(R / 2, -0.035), arrowprops={"arrowstyle": "<->", "lw": 0.8})
    a1.text(R / 2 + 0.1, -0.05, r"$k/r$", fontsize=8, va="center")
    a1.set_xlim(-2.5, 2.5)
    a1.set_ylim(-0.1, 1.02)
    a1.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    a1.set_xlabel(r"$(N-N_{1/2})/k$")
    a1.set_ylabel("rate per erased qubit")
    leg = a1.legend(frameon=False, loc="upper left", handlelength=1.6, ncol=1, borderaxespad=0.3, labelspacing=0.25)
    a1.add_artist(leg)
    style = [a1.plot([], [], "-", color="k", lw=1.0)[0], a1.plot([], [], "--", color="k", lw=1.0)[0]]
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

    # (b) Single erasures on the left, exact sample statistics on the right.
    red, grey = "#b2182b", "#474e55"
    left = fig.add_axes([0.17, 0.11, 0.36, 0.30])
    right = fig.add_axes([0.665, 0.11, 0.305, 0.30])
    for ax in (left, right):
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(length=2.2, pad=2, width=0.55, labelsize=7)
    left.set(xlim=(-30, 10), xticks=[-30, -20, -10, 0, 10], ylim=(0, 1.02), yticks=[0, 0.25, 0.5, 0.75, 1])
    left.set_ylabel(r"Fluctuating fraction $A$", fontsize=8, labelpad=2)
    left.set_xlabel(r"Erasures $N-N_0$", fontsize=8, labelpad=2)
    left.set_title("(b)", loc="left", fontsize=8, pad=3)
    left.text(-29, 0.86, "3D toric", color=grey, fontsize=6.7)
    left.text(-29, 0.66, "X-cube", color=red, fontsize=6.7)
    left.text(-29, 0.055, "$L=32$", fontsize=6.5)

    for values, col in [(P["toric_trace"], grey), (P["xcube_trace"], red)]:
        j = 29
        drops = -np.diff(values)
        left.step(np.arange(len(values)) - j - 1, values, where="post", color=col, lw=1.1)
        if col == grey:
            left.plot([0, 0], values[j : j + 2], color=grey, lw=1.9)
            left.text(0, 0.86, f"{drops[j]:.3f}", ha="center", color=grey, fontsize=6.4)
            continue
        left.text(1, 0.21, f"{drops[j]:.2f}", color=red, fontsize=6.4)
        for offset, pos in [(-18, (-22, 0.36)), (-12, (-10, 0.62)), (-11, (-4.9, 0.456))]:
            i = j + offset
            left.annotate(
                f"{drops[i]:.2f}",
                (offset, (values[i] + values[i + 1]) / 2),
                pos,
                ha="center",
                fontsize=6.3,
                color=red,
                arrowprops={"shrinkA": 0, "shrinkB": 0, "arrowstyle": "-", "color": red, "lw": 0.45},
            )

    right.set_yscale("log", base=2)
    right.set(ylim=(0.043, 0.68), xlim=(0.5, 4.5), xticks=range(1, 5))
    right.set_yticks([1 / 16, 1 / 8, 1 / 4, 1 / 2], labels=["1/16", "1/8", "1/4", "1/2"])
    right.set_title("Share of jump", fontsize=7.5, pad=3)
    right.set_xlabel("Time order", fontsize=8, labelpad=2)
    right.grid(axis="y", lw=0.5, color=".77", ls="--")
    codes = [
        ("xcube", "X-cube", red, "o"),
        ("checkerboard", "Checkerboard", "#762a83", "s"),
        ("haah", "Haah", "#e08214", "D"),
    ]
    for i, (code, name, color, marker) in enumerate(codes):
        shares = np.array([cascade_shares(row, slice(60, 62)) for row in P[code + "_windows"]])
        lo, med, hi = np.quantile(shares, [0.1, 0.5, 0.9], axis=0)
        ordered = np.all(np.diff(shares, axis=1) > 0, axis=1).sum()
        print(f"{code}: {ordered}/{len(shares)} increasing, medians {med.round(4)}")
        right.errorbar(
            np.arange(1, 5) + (i - 1) * 0.22,
            med,
            yerr=[med - lo, hi - med],
            fmt=marker,
            ms=2.7,
            capsize=1,
            elinewidth=0.8,
            mew=0.6,
            color=color,
            label=name,
        )
    fig.legend(
        *right.get_legend_handles_labels(),
        loc="center",
        bbox_to_anchor=(0.615, 0.464),
        ncol=3,
        frameon=False,
        handletextpad=0.25,
        handlelength=0.8,
        columnspacing=0.95,
        fontsize=6.8,
    )

    return fig


def draw_cartoon(a: Axes) -> None:
    """Free vs fixed surface around the same central plaquette (schematic 2D section)."""
    a.set(xlim=(-0.65, 12.85), ylim=(-1.15, 6.1))
    a.set_aspect("equal")
    a.axis("off")
    for offset, fixed in [(0.0, False), (7.1, True)]:
        col = BLUE if fixed else RED
        a.text(offset + 2.5, 5.77, "Fixed surface" if fixed else "Free surface", ha="center", size=7.4)
        for i in range(6):
            a.plot([offset, offset + 5], [i, i], lw=0.55, color="#c6cdd4")
            a.plot([offset + i, offset + i], [0, 5], lw=0.55, color="#c6cdd4")
        a.add_patch(Rectangle((offset, 0), 5, 5, fill=False, ls="-" if fixed else (0, (2, 2)), ec="#354555", lw=0.95))
        a.add_patch(Rectangle((offset + 2, 2), 1, 1, fc=col, ec=col, lw=1.2, zorder=3))
        for i in range(6):
            for j in range(6):
                edge = min(i, 5 - i, j, 5 - j) == 0
                focus = i in (2, 3) and j in (2, 3)
                a.plot(
                    offset + i,
                    j,
                    "o",
                    ms=4.3 if edge else 3.2,
                    mew=0.8,
                    mec=col if focus else "#354555" if edge else "#8794a2",
                    mfc="#354555" if fixed and edge else "white",
                    zorder=4,
                )
        a.text(
            offset + 2.5,
            2.5,
            "+" if fixed else "±",
            size=8,
            weight="normal",
            color="white",
            ha="center",
            va="center",
            zorder=6,
        )
        a.text(offset + 2.5, -0.94, r"$P=+1$" if fixed else r"$P=\pm 1$", color=col, ha="center", size=8)


def style(ax: Axes) -> None:
    ax.spines[["right", "top"]].set_visible(False)
    ax.tick_params(length=2.3, pad=2, width=0.6)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#e3e7eb", lw=0.5)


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
    fig = plt.figure(figsize=(7.05, 1.97))
    a = fig.add_axes([0.002, 0.09, 0.283, 0.79])
    b = fig.add_axes([0.357, 0.235, 0.277, 0.60])
    c = fig.add_axes([0.718, 0.235, 0.272, 0.60])
    draw_cartoon(a)
    fig.canvas.draw()
    for ax, label in zip((a, b, c), ("(a)", "(b)", "(c)"), strict=False):
        ax.set_title(
            label,
            loc="left",
            fontsize=8,
            fontweight="normal",
            pad=3,
            y=(0.835 - ax.get_position().y0) / ax.get_position().height,
        )
    for ax in (b, c):
        ax.spines[["top", "right"]].set_visible(False)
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
    b.set_ylabel("Fluctuation probability", labelpad=1)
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
    b.text(pc, 0.751, "$p_c$", ha="center", size=7, bbox=dict(facecolor="white", edgecolor="none", pad=0.3))
    f_pc, w_pc, gap_pc = d[d[:, 1] == pc, 3:6][0]
    b.annotate(
        "",
        (pc, f_pc),
        (pc, w_pc),
        arrowprops=dict(arrowstyle="<->", color=".22", lw=0.8, shrinkA=0, shrinkB=0, mutation_scale=7),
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
        ("haah", "Haah", 0.5, "#c96804", "^", 0.904, 0.995),
        ("checkerboard", "Checkerboard", 0.5, "#762a83", "s", 0.871, 0.77),
        ("xcube", "X-cube", pc, RED, "o", 0.458, 0.56),
        ("layers", "Toric layers", 0.5, BLUE, "D", 0.00564, 0.095),
    ]:
        x, z, e = points[code].T
        if code == "xcube":
            assert np.isclose(z[-1], gap_pc)
        c.plot(x, z, color=col, lw=0.65, alpha=0.32)
        c.errorbar(x, z, yerr=e, color=col, marker=m, ms=3.2, ls="none", capsize=1.5, elinewidth=0.7)
        c.plot([8, 48], [r, r], ls="--", lw=0.92, color=col)
        c.text(48, y, label, color=col, size=7.2, va="center", ha="right")
    c.set(xlim=(6, 50), ylim=(-0.035, 1.07), xticks=[8, 16, 24, 32, 48], yticks=[0, 0.25, 0.5, 0.75, 1])
    c.set_xlabel("Box size $L$", labelpad=2)
    c.set_ylabel(r"Gap $\Delta_B(p_c)$", labelpad=1)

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
        {"font.size": 10, "axes.labelsize": 11, "legend.fontsize": 9, "xtick.labelsize": 9.5, "ytick.labelsize": 9.5}
    )
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.6, 2.9))
    for key, lab, c, mk in CODES:
        L, gap, se, gnk, nk = d[key].T
        a1.errorbar(L, gap, yerr=se, color=c, marker=mk, ms=4.5, lw=1.3, capsize=2, label=lab)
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
