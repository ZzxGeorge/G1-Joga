"""Tensor-only form of Joga Appendix B.2 equations (9)--(10)."""

import torch


def torque_speed_bounds(velocity: torch.Tensor, velocity_limit: torch.Tensor, effort_limit: torch.Tensor):
    ratio = velocity / velocity_limit.clamp_min(1e-6)
    lower = -effort_limit * (1.0 + ratio.clamp(-1.0, 0.0))
    upper = effort_limit * (1.0 - ratio.clamp(0.0, 1.0))
    return lower, upper
