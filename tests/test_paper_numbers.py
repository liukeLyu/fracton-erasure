"""Small-size versions of the paper's numbers (slow: about 15 s; run with ``pytest -m slow``)."""

import numpy as np
import pytest

from fracton_erasure import checkerboard, half_loss_threshold, loss_rate, random_loss_curve, xcube

pytestmark = pytest.mark.slow


def test_xcube_rate_and_threshold_at_L12() -> None:
    code = xcube(12)
    rng = np.random.default_rng(12)
    curves = [random_loss_curve(code, rng) for _ in range(150)]
    r = loss_rate(curves)
    assert 0.43 < r < 0.50
    assert half_loss_threshold(curves) == pytest.approx(0.3562, abs=0.001)


def test_checkerboard_rate_at_L16() -> None:
    code = checkerboard(16)
    rng = np.random.default_rng(16)
    r = loss_rate([random_loss_curve(code, rng) for _ in range(100)])
    assert 0.84 < r < 0.91
