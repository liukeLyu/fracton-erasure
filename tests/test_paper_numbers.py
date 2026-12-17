"""Small-size versions of the paper's numbers (slow: about 15 s; run with ``pytest -m slow``)."""

import numpy as np
import pytest

from fracton_erasure import checkerboard, half_loss_threshold, ramp, random_loss_curve, xcube

pytestmark = pytest.mark.slow


def test_xcube_ramp_and_threshold_at_L12() -> None:
    code = xcube(12)
    rng = np.random.default_rng(12)
    curves = [random_loss_curve(code, rng) for _ in range(150)]
    R = np.mean([ramp(c)[0] for c in curves])
    assert 2.0 < R < 2.3  # paper: 2.15 within 4% for L = 12-64
    assert half_loss_threshold(curves) == pytest.approx(0.3562, abs=0.001)


def test_checkerboard_ramp_at_L16() -> None:
    code = checkerboard(16)
    rng = np.random.default_rng(16)
    R = np.mean([ramp(random_loss_curve(code, rng))[0] for _ in range(100)])
    assert 1.11 < R < 1.18  # paper: 1.11-1.15, flat in L
