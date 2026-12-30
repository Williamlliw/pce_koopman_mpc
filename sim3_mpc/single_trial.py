"""Algorithm-independent single-trial closed-loop runner for Node B."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from pce_koopman_mpc.controller_protocol import ControllerProtocol
from pce_koopman_mpc.environment import HopperEnvironment


@dataclass(frozen=True)
class SingleTrialResult:
    algorithm: str
    trial_id: int
    seed: int
    time: np.ndarray
    true_states: np.ndarray
    measured_states: np.ndarray
    commanded_inputs: np.ndarray
    actual_thrust: np.ndarray
    process_standard_normals: np.ndarray
    objectives: np.ndarray
    solver_status: tuple[str, ...]
    solve_time_s: np.ndarray
    minimum_height_risk_margin_m: np.ndarray
    minimum_attitude_lower_margin_rad: np.ndarray
    minimum_attitude_upper_margin_rad: np.ndarray
    maximum_predicted_attitude_standard_deviation_rad: np.ndarray
    attitude_chance_constraints_satisfied: np.ndarray
    success: bool
    status: str
    failure_reason: str | None


def run_single_trial(
    environment: HopperEnvironment,
    controller: ControllerProtocol,
    *,
    initial_state: np.ndarray,
    process_standard_normals: np.ndarray,
    trial_id: int,
    seed: int,
    previous_control: np.ndarray,
    position_tolerance_m: float = 2.0,
    stop_on_position_tolerance: bool = True,
    algorithm: str = "unknown",
) -> SingleTrialResult:
    """Run one controller without embedding algorithm-specific logic.

    When ``stop_on_position_tolerance`` is false, the trial continues to the
    configured maximum duration after first entering the position tolerance.
    The ``success`` flag still records whether the tolerance was reached.
    """
    disturbances = np.asarray(process_standard_normals, dtype=float)
    if disturbances.shape != (environment.max_steps, 3):
        raise ValueError(
            "process_standard_normals must have shape "
            f"({environment.max_steps}, 3)"
        )
    state = environment.reset(initial_state)
    previous = np.asarray(previous_control, dtype=float).reshape(3)
    controller.reset(state, previous)

    states = [state.copy()]
    measurements = [state.copy()]
    controls: list[np.ndarray] = []
    actual_thrust: list[float] = []
    used_disturbances: list[np.ndarray] = []
    objectives: list[float] = []
    statuses: list[str] = []
    solve_times: list[float] = []
    risk_margins: list[float] = []
    attitude_lower_margins: list[np.ndarray] = []
    attitude_upper_margins: list[np.ndarray] = []
    attitude_standard_deviations: list[np.ndarray] = []
    attitude_constraint_satisfaction: list[float] = []
    failure_reason: str | None = None
    status = "maximum duration reached"
    success = False

    for step in range(environment.max_steps):
        output = controller.solve(state, previous)
        statuses.append(output.solver_status)
        solve_times.append(float(output.solve_time_s))
        objectives.append(float(output.objective))
        risk_margins.append(float(output.minimum_height_risk_margin_m))
        if output.failure_reason is not None or not np.all(np.isfinite(output.control)):
            failure_reason = output.failure_reason or "nonfinite_controller_output"
            status = "controller solver failure"
            break

        try:
            step_result = environment.step(output.control, disturbances[step])
        except ValueError as error:
            failure_reason = str(error)
            status = "plant propagation failure"
            break

        controls.append(np.asarray(output.control, dtype=float).copy())
        actual_thrust.append(step_result.actual_thrust)
        used_disturbances.append(step_result.process_standard_normal)
        lower_margin = np.asarray(
            output.diagnostics.get(
                "attitude_lower_margins", np.full((1, 2), np.nan)
            ),
            dtype=float,
        ).reshape(-1, 2)
        upper_margin = np.asarray(
            output.diagnostics.get(
                "attitude_upper_margins", np.full((1, 2), np.nan)
            ),
            dtype=float,
        ).reshape(-1, 2)
        maximum_standard_deviation = np.asarray(
            output.diagnostics.get(
                "maximum_predicted_attitude_standard_deviation",
                np.full(2, np.nan),
            ),
            dtype=float,
        ).reshape(2)
        attitude_lower_margins.append(np.min(lower_margin, axis=0))
        attitude_upper_margins.append(np.min(upper_margin, axis=0))
        attitude_standard_deviations.append(maximum_standard_deviation)
        attitude_constraint_satisfaction.append(
            float(
                output.diagnostics.get(
                    "attitude_chance_constraints_satisfied", np.nan
                )
            )
        )
        state = step_result.state
        states.append(state.copy())
        measurements.append(step_result.measurement.copy())
        previous = np.asarray(output.control, dtype=float).copy()

        if np.linalg.norm(state[:3]) <= float(position_tolerance_m):
            success = True
            if stop_on_position_tolerance:
                status = "position tolerance reached"
                break

    if success and not stop_on_position_tolerance:
        status = "position tolerance reached during full-duration trial"

    step_count = len(states) - 1
    return SingleTrialResult(
        algorithm=algorithm,
        trial_id=int(trial_id),
        seed=int(seed),
        time=np.arange(step_count + 1, dtype=float) * environment.sample_time,
        true_states=np.asarray(states, dtype=float).T,
        measured_states=np.asarray(measurements, dtype=float).T,
        commanded_inputs=(
            np.asarray(controls, dtype=float).T
            if controls
            else np.empty((3, 0), dtype=float)
        ),
        actual_thrust=np.asarray(actual_thrust, dtype=float),
        process_standard_normals=(
            np.asarray(used_disturbances, dtype=float)
            if used_disturbances
            else np.empty((0, 3), dtype=float)
        ),
        objectives=np.asarray(objectives, dtype=float),
        solver_status=tuple(statuses),
        solve_time_s=np.asarray(solve_times, dtype=float),
        minimum_height_risk_margin_m=np.asarray(risk_margins, dtype=float),
        minimum_attitude_lower_margin_rad=np.asarray(
            attitude_lower_margins, dtype=float
        ).reshape(-1, 2),
        minimum_attitude_upper_margin_rad=np.asarray(
            attitude_upper_margins, dtype=float
        ).reshape(-1, 2),
        maximum_predicted_attitude_standard_deviation_rad=np.asarray(
            attitude_standard_deviations, dtype=float
        ).reshape(-1, 2),
        attitude_chance_constraints_satisfied=np.asarray(
            attitude_constraint_satisfaction, dtype=float
        ),
        success=success,
        status=status,
        failure_reason=failure_reason,
    )
