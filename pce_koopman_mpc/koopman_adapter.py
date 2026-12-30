"""Adapter exposing the frozen stage-3 Koopman MPC through the common protocol."""

from __future__ import annotations

import time

import numpy as np

from pce_koopman_mpc.controller_protocol import ControllerOutput
from pce_koopman_mpc.mpc import (
    HEIGHT_NORMALIZED_MEAN_SCALE,
    MPCSolveError,
    PreparedBilinearInput,
    build_hopper_mpc,
    normalized_hover_input,
)
from pce_koopman_mpc.hopper_closed_loop import PCE_KOOPMAN_STATE_SIZE
from pce_koopman_mpc.hopper import Hopper


def feedback_statistics_state(true_state: np.ndarray) -> np.ndarray:
    """Build the exact-feedback 17-D state expected by the frozen model."""
    state = np.asarray(true_state, dtype=float).reshape(-1)
    if state.shape != (Hopper.state_size,):
        raise ValueError("true_state must contain nine physical hopper states")
    return np.concatenate((state, np.zeros(PCE_KOOPMAN_STATE_SIZE - state.size)))


class KoopmanControllerAdapter:
    """Keep all Koopman-specific state behind the common controller boundary."""

    algorithm_name = "pce_koopman_mpc"

    def __init__(
        self,
        model,
        learned_model,
        plant: Hopper,
        *,
        horizon: int = 40,
    ) -> None:
        self.model = model
        self.learned_model = learned_model
        self.plant = plant
        self.controller = build_hopper_mpc(
            model, plant, horizon=int(horizon), A=learned_model.A
        )
        self.frozen_input = PreparedBilinearInput(learned_model)
        self.previous_normalized_control = normalized_hover_input(model, plant)

    def reset(self, initial_measurement: np.ndarray, previous_control: np.ndarray) -> None:
        measurement = np.asarray(initial_measurement, dtype=float).reshape(-1)
        previous = np.asarray(previous_control, dtype=float).reshape(3)
        if measurement.shape != (9,):
            raise ValueError("initial_measurement must have shape (9,)")
        self.controller.reset()
        self.previous_normalized_control = np.asarray(
            self.model.normalize_input(previous), dtype=float
        ).reshape(3)

    def solve(
        self, measurement: np.ndarray, previous_control: np.ndarray
    ) -> ControllerOutput:
        state = np.asarray(measurement, dtype=float).reshape(-1)
        previous = np.asarray(previous_control, dtype=float).reshape(3)
        feedback = feedback_statistics_state(state)
        lifted = self.model.lift(self.model.normalize_state(feedback))[:, 0]
        effective_b = self.frozen_input(lifted)
        previous_normalized = np.asarray(
            self.model.normalize_input(previous), dtype=float
        ).reshape(3)

        started = time.perf_counter()
        try:
            sequence, objective = self.controller.solve(
                lifted,
                self.learned_model.A,
                effective_b,
                previous_normalized,
            )
        except MPCSolveError as error:
            elapsed = time.perf_counter() - started
            return ControllerOutput(
                control=np.full(3, np.nan),
                control_sequence=np.empty((3, 0)),
                solver_status="failed",
                objective=np.nan,
                solve_time_s=elapsed,
                failure_reason=str(error),
            )
        elapsed = time.perf_counter() - started
        normalized_sequence = np.asarray(sequence, dtype=float).reshape(-1)
        normalized_sequence = normalized_sequence.reshape(-1, 3).T
        physical_sequence = np.asarray(
            self.model.denormalize_input(normalized_sequence), dtype=float
        ).reshape(3, -1)
        first_control = physical_sequence[:, 0].copy()
        # The PK-MPC constraint row is now normalized-height valued, while the
        # shared baseline protocol stores physical height-risk margin in metres.
        margin = (
            self.controller.minimum_predicted_constraint(sequence, row=0)
            * HEIGHT_NORMALIZED_MEAN_SCALE
        )
        self.previous_normalized_control = normalized_sequence[:, 0].copy()
        return ControllerOutput(
            control=first_control,
            control_sequence=physical_sequence,
            solver_status="success",
            objective=float(objective),
            solve_time_s=elapsed,
            minimum_height_risk_margin_m=float(margin),
            diagnostics={"normalized_control_sequence": normalized_sequence.copy()},
        )
