"""Independent checks of the conventions used in the Letter and supplement."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

import fracton_erasure as fe


def test_rate_averages_widths_before_inverting():
    code = fe.xcube(4)
    rng = np.random.default_rng(1)
    curves = [fe.random_loss_curve(code, rng) for _ in range(5)]
    widths = []
    for c in curves:
        events = np.flatnonzero(np.diff(c.k_lost))
        widths.append(events[15] - events[5])  # k = 21
    assert len(set(widths)) > 1
    assert fe.loss_rate(curves) == pytest.approx(10.5 / np.mean(widths))


def test_first_loss_either_sector_and_entropy():
    code = fe.haah(4)
    swapped = replace(code, hx=code.hz, hz=code.hx)
    rng = np.random.default_rng(9)
    different_halves = False
    for _ in range(10):
        c = fe.random_loss_curve(code, rng)
        x = fe.loss_curve(swapped, c.order)
        z_events, x_events = (np.flatnonzero(np.diff(v.k_lost)) + 1 for v in (c, x))
        first = min(z_events[0], x_events[0])
        half = min(z_events[6], x_events[6])  # k = 14
        different_halves |= x_events[6] != z_events[6]
        assert fe.first_loss_gap(code, c) == (half - first) / 14
        assert fe.first_loss_gap(swapped, x) == (half - first) / 14
        bits = fe.entropy_bits(code, c)
        for n in (0, first - 1, half, code.n):
            assert bits[n] == code.hx.shape[0] - fe.rank_dense(code.hx[:, c.order[:n]].toarray())
    assert different_halves


def test_cascade_keeps_time_order():
    rates = np.ones(160)
    for j, drop in zip([70, 72, 76, 80], [0.2, 0.1, 0.05, 0.45], strict=True):
        rates[j:] -= drop
    np.testing.assert_allclose(fe.cascade_shares(rates), np.array([0.2, 0.1, 0.05, 0.45]) / 0.8)
    with pytest.raises(ValueError):
        fe.cascade_shares(rates[:90])


def test_table_s2():
    expected = {
        "xcube": (48, [0.029, 0.058, 0.115, 0.230]),
        "checkerboard": (400, [0.055, 0.109, 0.218, 0.435]),
        "haah": (400, [0.056, 0.113, 0.225, 0.451]),
    }
    with np.load(Path(__file__).parents[1] / "figures" / "table_s2.npz") as data:
        for code, (count, medians) in expected.items():
            drops = np.array([fe.cascade_drops(row) for row in data[code]])
            assert drops.shape == (count, 4)
            assert np.all(np.diff(drops, axis=1) > 0)
            np.testing.assert_allclose(np.median(drops, axis=0), medians, atol=0.0005)


def test_archived_cascades():
    with np.load(Path(__file__).parents[1] / "figures" / "fig2.npz") as data:
        for name, expected in [("xcube", 199), ("checkerboard", 393), ("haah", 400)]:
            shares = [fe.cascade_shares(row, slice(60, 62)) for row in data[name + "_windows"]]
            assert np.all(np.diff(shares, axis=1) > 0, axis=1).sum() == expected


def test_boundary_against_direct_ranks():
    box = fe.boundary_box("xcube", 4)
    assert len(box.free) == 192 and len(box.core) == 24
    u = np.random.default_rng(7).random(192)
    p = 0.36
    free, fixed = box.measure(p, u)
    assert free > fixed >= 0
    for cols, value in [(box.free, free), (box.fixed, fixed)]:
        h = np.array([[(col >> j) & 1 for col in cols] for j in range(max(cols).bit_length())], np.uint8)
        base = h[:, u < p]
        rank = fe.rank_dense(base)
        count = sum(fe.rank_dense(np.column_stack((base, h[:, q]))) > rank for q in box.core if u[q] >= p)
        assert value == pytest.approx(count / ((1 - p) * 24))


@pytest.mark.parametrize("depth", [0, 2, 4])
def test_cnot_layers(depth):
    c = fe.cnot_layers(4, depth, np.random.default_rng(17))
    assert c.commutes() and c.k() == 8
    assert ((c.hx != fe.toric_layers(4).hx).nnz > 0) == (depth > 0)


def test_archived_loss_counts_and_entropy():
    root = Path(__file__).parents[1] / "figures"
    with np.load(root / "fig1.npz") as data:
        events = data["layers_all"]
        assert events.shape == (200, 128)
        assert np.count_nonzero(events[:, 64] > events[:, 63] + 40) == 156
        for key, expected in [("xcube", 0.458), ("checkerboard", 0.871), ("haah", 0.904), ("layers", 0.00564)]:
            size, inverse, _ = data[key + "_widths"][-1]
            assert size == 64
            assert 1 / inverse == pytest.approx(expected, rel=0.001)
    _, _, initial, before = np.loadtxt(root / "entropy.csv", delimiter=",", skiprows=1).T
    assert len(before) == 32
    assert np.median(before / initial) == pytest.approx(0.0395, abs=1e-5)
