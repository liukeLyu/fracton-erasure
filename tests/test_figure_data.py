"""Check the published summary values against the bundled numerical inputs."""

from pathlib import Path

import numpy as np

from fracton_erasure import cascade_drops

DATA = Path(__file__).resolve().parents[1] / "figures"


def test_table_s1_largest_sizes():
    with np.load(DATA / "fig1.npz") as data:
        for code, rate in (("xcube", 0.458), ("checkerboard", 0.871), ("haah", 0.904), ("layers", 0.00564)):
            size, inverse_rate, _ = data[code + "_widths"][-1]
            assert size == 64
            assert round(1 / inverse_rate, 5 if code == "layers" else 3) == rate


def test_table_s2_absolute_drops():
    expected = {
        "xcube": (48, [0.029, 0.058, 0.115, 0.230]),
        "checkerboard": (400, [0.055, 0.109, 0.218, 0.435]),
        "haah": (400, [0.056, 0.113, 0.225, 0.451]),
    }
    with np.load(DATA / "table_s2.npz") as data:
        for code, (orders, medians) in expected.items():
            windows = data[code]
            assert windows.shape == (orders, 122)
            drops = np.array([cascade_drops(row) for row in windows])
            assert np.all(np.diff(drops, axis=1) > 0)
            np.testing.assert_array_equal(np.median(drops, axis=0).round(3), medians)


def test_entropy_remaining():
    with np.load(DATA / "fig2.npz") as data:
        bits = data["xcube_bits"]
        n = 3 * 32**3
        assert len(bits) == n + 1
        assert data["xcube_lost"][round(0.30 * n)] == 0
        assert round(100 * bits[round(0.30 * n)] / bits[0]) == 13
    rows = np.loadtxt(DATA / "entropy_L64.csv", delimiter=",", skiprows=1)
    assert len(rows) == 100
    assert round(100 * np.median(rows[:, 3] / rows[:, 2]), 1) == 1.2


def test_boundary_gaps():
    with np.load(DATA / "fig3.npz") as data:
        for code, gaps in (("xcube", [0.463, 0.452]), ("checkerboard", [0.868, 0.882]), ("haah", [0.895, 0.902])):
            sizes, means, _ = data[code][-2:].T
            np.testing.assert_array_equal(sizes, [32, 48])
            np.testing.assert_array_equal(means.round(3), gaps)
