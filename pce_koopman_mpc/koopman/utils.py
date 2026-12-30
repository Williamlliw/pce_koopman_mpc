"""Numerical utilities used by the standalone K-MPC package."""

from typing import Callable

import numpy as np


Array = np.ndarray


def discretize_system(
    dynamics: Callable[[Array, Array], Array],
    state: Array,
    control: Array,
    sample_time: float,
) -> Array:
    """Advance continuous dynamics by one fixed-input RK4 step."""
    k1 = dynamics(state, control)
    k2 = dynamics(state + 0.5 * sample_time * k1, control)
    k3 = dynamics(state + 0.5 * sample_time * k2, control)
    k4 = dynamics(state + sample_time * k3, control)
    following = state + sample_time * (k1 + 2 * k2 + 2 * k3 + k4) / 6.0
    if not np.all(np.isfinite(state)) or not np.all(np.isfinite(control)):
        raise ValueError("integration input contains NaN or infinity")
    if not np.all(np.isfinite(following)):
        raise ValueError("integration result contains NaN or infinity")
    return following
