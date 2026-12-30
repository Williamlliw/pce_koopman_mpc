"""Common true hopper environment used by both comparison controllers."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from pce_koopman_mpc.hopper import Hopper


@dataclass(frozen=True)
class EnvironmentStep:
    """Observable result of one true-plant propagation."""

    state: np.ndarray
    measurement: np.ndarray
    actual_thrust: float
    process_standard_normal: np.ndarray


class HopperEnvironment:
    """Own only the true plant, measurement, and physical propagation."""

    def __init__(self, plant: Hopper, *, measurement_noise: bool = False) -> None:
        if measurement_noise:
            raise NotImplementedError("measurement noise is not enabled in Node B")
        self.plant = plant
        self.measurement_noise = bool(measurement_noise)
        self.state = np.zeros(plant.state_size, dtype=float)

    @property
    def sample_time(self) -> float:
        return self.plant.sample_time

    @property
    def max_steps(self) -> int:
        return self.plant.n_steps

    def reset(self, initial_state: np.ndarray) -> np.ndarray:
        state = np.asarray(initial_state, dtype=float).reshape(-1)
        if state.shape != (self.plant.state_size,):
            raise ValueError("initial_state must contain nine physical states")
        if not np.all(np.isfinite(state)) or state[self.plant.mass_index] <= 0.0:
            raise ValueError("initial_state must be finite and have positive mass")
        self.state = state.copy()
        return self.observe()

    def observe(self) -> np.ndarray:
        """Return this environment's measurement without controller knowledge."""
        return self.state.copy()

    def step(
        self, control: np.ndarray, process_standard_normal: np.ndarray
    ) -> EnvironmentStep:
        noise = np.asarray(process_standard_normal, dtype=float).reshape(-1)
        if noise.shape != (3,):
            raise ValueError("process_standard_normal must have shape (3,)")
        next_state, actual_thrust = self.plant.dynamics(
            self.state,
            np.asarray(control, dtype=float),
            return_actual_thrust=True,
            standard_normal=noise,
        )
        next_state = np.asarray(next_state, dtype=float).reshape(-1)
        if not np.all(np.isfinite(next_state)):
            raise ValueError("true plant returned a nonfinite state")
        if next_state[self.plant.mass_index] <= 0.0:
            raise ValueError("true plant mass became nonpositive")
        self.state = next_state
        return EnvironmentStep(
            state=self.state.copy(),
            measurement=self.observe(),
            actual_thrust=float(actual_thrust),
            process_standard_normal=noise.copy(),
        )
