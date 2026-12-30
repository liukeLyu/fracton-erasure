"""Exact erasure of CSS codes: how many logical qubits are lost, and how fast, as qubits are erased one by one."""

from .codes import CODES, CSSCode, checkerboard, haah, haah_k, toric3d, toric_layers, xcube
from .conditional import (
    KernelTracker,
    cascade_drops,
    cascade_shares,
    conditional_rate,
    conditional_rate_curve,
    single_erasure_drops,
)
from .controls import BoundaryBox, boundary_box, cnot_layers
from .erasure import (
    LossCurve,
    entropy_bits,
    first_loss_gap,
    half_loss_threshold,
    k_lost_direct,
    loss_curve,
    loss_points,
    loss_rate,
    ramp,
    random_loss_curve,
    rate_step,
    x_type_loss,
)
from .gf2 import columns_as_ints, prefix_ranks, rank, rank_dense

__all__ = [
    "cascade_drops",
    "cascade_shares",
    "BoundaryBox",
    "boundary_box",
    "cnot_layers",
    "entropy_bits",
    "first_loss_gap",
    "loss_rate",
    "CODES",
    "CSSCode",
    "KernelTracker",
    "LossCurve",
    "checkerboard",
    "columns_as_ints",
    "conditional_rate",
    "conditional_rate_curve",
    "half_loss_threshold",
    "haah",
    "haah_k",
    "k_lost_direct",
    "loss_curve",
    "loss_points",
    "prefix_ranks",
    "ramp",
    "random_loss_curve",
    "rank",
    "rank_dense",
    "rate_step",
    "single_erasure_drops",
    "toric3d",
    "toric_layers",
    "x_type_loss",
    "xcube",
]

__version__ = "0.1.0.dev0"
