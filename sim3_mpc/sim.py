"""Train the stage-2 model and run the specialized stage-3 hopper MPC loop."""

from __future__ import annotations

import argparse
from datetime import datetime
from dataclasses import dataclass
from pathlib import Path
import sys
import time

import matplotlib.pyplot as plt
import numpy as np
from scipy.io import savemat


REPOSITORY_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPOSITORY_ROOT))

from pce_koopman_mpc.training_closed_loop import TRAINING_DATASET_PATH, load_or_generate_training_data, train_koopman_model
from pce_koopman_mpc.koopman import BilinearEDMDResult, KoopmanModel  # noqa: E402
from pce_koopman_mpc.mpc import (  # noqa: E402
    HORIZON,
    MAXIMUM_RUN_TIME,
    MPCSolveError,
    POSITION_TOLERANCE,
    PreparedBilinearInput,
    THRUST_ORIGINAL_LOWER_BOUND,
    THRUST_ORIGINAL_UPPER_BOUND,
    build_hopper_mpc,
    normalized_hover_input,
)
from pce_koopman_mpc.hopper_closed_loop import (  # noqa: E402
    PCE_KOOPMAN_STATE_SIZE,
)
from pce_koopman_mpc.hopper import Hopper  # noqa: E402


OUTPUT_DIRECTORY = REPOSITORY_ROOT / "results/03_hopper_closed_loop" / ("run_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
RESULT_PATH = OUTPUT_DIRECTORY / "closed_loop_results.npz"
MAT_RESULT_PATH = OUTPUT_DIRECTORY / "closed_loop_results.mat"
FIGURE_PATH = OUTPUT_DIRECTORY / "hopper_pce_koopman_mpc_closed_loop.png"


@dataclass(frozen=True)
class HopperMPCResult:
    """Closed-loop data retained even when an explicit QP failure occurs."""

    time: np.ndarray
    states: np.ndarray
    commanded_inputs: np.ndarray
    actual_thrust: np.ndarray
    objective: np.ndarray
    solve_time: np.ndarray
    minimum_predicted_height_margin: np.ndarray
    minimum_predicted_attitude_lower_margin: np.ndarray
    minimum_predicted_attitude_upper_margin: np.ndarray
    maximum_predicted_attitude_standard_deviation: np.ndarray
    attitude_chance_constraints_satisfied: np.ndarray
    success: bool
    status: str


def feedback_statistics_state(true_state: np.ndarray) -> np.ndarray:
    """Append zero measured deviations to an exactly observed 9-D plant state."""
    state = np.asarray(true_state, dtype=float).reshape(-1)
    if state.shape != (Hopper.state_size,):
        raise ValueError("true_state must contain the nine physical hopper states")
    return np.concatenate(
        (state, np.zeros(PCE_KOOPMAN_STATE_SIZE - Hopper.state_size))
    )


def run_closed_loop(
    plant: Hopper,
    model: KoopmanModel,
    learned_model: BilinearEDMDResult,
    *,
    horizon: int = HORIZON,
    position_tolerance: float = POSITION_TOLERANCE,
) -> HopperMPCResult:
    """Run the dedicated exact-feedback, frozen-bilinear receding-horizon loop."""
    initialization_started = time.perf_counter()
    controller = build_hopper_mpc(
        model,
        plant,
        horizon=horizon,
        A=learned_model.A,
    )
    frozen_input = PreparedBilinearInput(learned_model)
    previous_control = normalized_hover_input(model, plant)
    print(
        f"MPC initialization complete: {time.perf_counter() - initialization_started:.6f} s",
        flush=True,
    )
    current_state = np.array(
        [800.0, 0.5, 200.0, 0.0, 0.0, 0.0, 450.0, np.pi / 2.0, 0.0]
    )

    state_history = [current_state.copy()]
    input_history: list[np.ndarray] = []
    actual_thrust_history: list[float] = []
    objective_history: list[float] = []
    solve_time_history: list[float] = []
    height_margin_history: list[float] = []
    attitude_lower_margin_history: list[np.ndarray] = []
    attitude_upper_margin_history: list[np.ndarray] = []
    attitude_standard_deviation_history: list[np.ndarray] = []
    attitude_constraint_satisfaction_history: list[bool] = []
    status = "maximum duration reached"
    success = False

    if np.linalg.norm(current_state[:3]) <= position_tolerance:
        return HopperMPCResult(
            time=np.array([0.0]),
            states=np.asarray(state_history).T,
            commanded_inputs=np.empty((3, 0)),
            actual_thrust=np.empty(0),
            objective=np.empty(0),
            solve_time=np.empty(0),
            minimum_predicted_height_margin=np.empty(0),
            minimum_predicted_attitude_lower_margin=np.empty((2, 0)),
            minimum_predicted_attitude_upper_margin=np.empty((2, 0)),
            maximum_predicted_attitude_standard_deviation=np.empty((2, 0)),
            attitude_chance_constraints_satisfied=np.empty(0, dtype=bool),
            success=True,
            status="position tolerance reached",
        )

    for step in range(plant.n_steps):
        feedback = feedback_statistics_state(current_state)
        normalized_feedback = model.normalize_state(feedback)
        lifted_feedback = model.lift(normalized_feedback)[:, 0]
        effective_b = frozen_input(lifted_feedback)

        started = time.perf_counter()
        try:
            sequence, objective = controller.solve(
                lifted_feedback,
                learned_model.A,
                effective_b,
                previous_control,
            )
        except MPCSolveError as error:
            solve_time_history.append(time.perf_counter() - started)
            status = str(error)
            break
        solve_time_history.append(time.perf_counter() - started)

        normalized_control = sequence[:3, 0]
        physical_control = np.asarray(
            model.denormalize_input(normalized_control), dtype=float
        ).reshape(3)
        try:
            current_state, actual_thrust = plant.dynamics(
                current_state,
                physical_control,
                return_actual_thrust=True,
            )
        except ValueError as error:
            status = f"plant propagation failed: {error}"
            break

        input_history.append(physical_control)
        actual_thrust_history.append(float(actual_thrust))
        objective_history.append(float(objective))
        height_margin_history.append(
            # Row 0 is expressed in normalized-height coordinates:
            # x2_normalized - kappa * sigma_x2 / 1000.
            controller.minimum_predicted_constraint(sequence, row=0)
        )
        lower_margins, upper_margins = controller.process_constraint_margins(
            sequence
        )
        process_values = controller.process_constraint_values(sequence)
        # Process rows: height, phi lower/upper, psi lower/upper.
        attitude_lower_margin_history.append(
            np.min(lower_margins[:, [1, 3]], axis=0)
        )
        attitude_upper_margin_history.append(
            np.min(upper_margins[:, [2, 4]], axis=0)
        )
        attitude_standard_deviation_history.append(
            np.column_stack(
                (
                    (process_values[:, 2] - process_values[:, 1])
                    / (2.0 * controller.definition.chance_constraint_kappa),
                    (process_values[:, 4] - process_values[:, 3])
                    / (2.0 * controller.definition.chance_constraint_kappa),
                )
            ).max(axis=0)
        )
        attitude_constraint_satisfaction_history.append(
            bool(
                np.all(lower_margins[:, [1, 3]] >= 0.0)
                and np.all(upper_margins[:, [2, 4]] >= 0.0)
            )
        )
        state_history.append(np.asarray(current_state, dtype=float).copy())
        previous_control = normalized_control.copy()
        completed_steps = step + 1
        if completed_steps % 10 == 0:
            print(
                f"Simulation progress: {completed_steps}/{plant.n_steps} steps "
                f"({100.0 * completed_steps / plant.n_steps:.1f}%), "
                f"simulation time={completed_steps * plant.sample_time:.2f} s",
                flush=True,
            )

        if np.linalg.norm(current_state[:3]) <= position_tolerance:
            success = True
            status = "position tolerance reached"
            break

    step_count = len(state_history) - 1
    return HopperMPCResult(
        time=np.arange(step_count + 1, dtype=float) * plant.sample_time,
        states=np.asarray(state_history, dtype=float).T,
        commanded_inputs=(
            np.asarray(input_history, dtype=float).T
            if input_history
            else np.empty((3, 0))
        ),
        actual_thrust=np.asarray(actual_thrust_history, dtype=float),
        objective=np.asarray(objective_history, dtype=float),
        solve_time=np.asarray(solve_time_history, dtype=float),
        minimum_predicted_height_margin=np.asarray(height_margin_history, dtype=float),
        minimum_predicted_attitude_lower_margin=(
            np.asarray(attitude_lower_margin_history, dtype=float).T
            if attitude_lower_margin_history
            else np.empty((2, 0))
        ),
        minimum_predicted_attitude_upper_margin=(
            np.asarray(attitude_upper_margin_history, dtype=float).T
            if attitude_upper_margin_history
            else np.empty((2, 0))
        ),
        maximum_predicted_attitude_standard_deviation=(
            np.asarray(attitude_standard_deviation_history, dtype=float).T
            if attitude_standard_deviation_history
            else np.empty((2, 0))
        ),
        attitude_chance_constraints_satisfied=np.asarray(
            attitude_constraint_satisfaction_history, dtype=bool
        ),
        success=success,
        status=status,
    )


def save_result(result: HopperMPCResult, path: Path = RESULT_PATH) -> None:
    """Save all available closed-loop samples, including partial failure data."""
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        time=result.time,
        states=result.states,
        commanded_inputs=result.commanded_inputs,
        actual_thrust=result.actual_thrust,
        objective=result.objective,
        solve_time=result.solve_time,
        minimum_predicted_height_margin=result.minimum_predicted_height_margin,
        minimum_predicted_attitude_lower_margin=result.minimum_predicted_attitude_lower_margin,
        minimum_predicted_attitude_upper_margin=result.minimum_predicted_attitude_upper_margin,
        maximum_predicted_attitude_standard_deviation=result.maximum_predicted_attitude_standard_deviation,
        attitude_chance_constraints_satisfied=result.attitude_chance_constraints_satisfied,
        success=np.asarray(result.success),
        status=np.asarray(result.status),
    )
    print(f"Closed-loop data saved: {path.resolve()}")


def print_final_state(result: HopperMPCResult) -> None:
    """Print the final physical state and the last applied thrust vector."""
    final_state = np.asarray(result.states[:, -1], dtype=float)
    position = final_state[Hopper.position_slice]
    velocity = final_state[Hopper.velocity_slice]

    # The plant applies the last thrust using the state immediately before the
    # final propagation step.  Use that state here so the printed vector is
    # consistent with the actual thrust returned by ``plant.dynamics``.
    if result.actual_thrust.size and result.states.shape[1] >= 2:
        thrust_state = result.states[:, -2]
        phi, psi = thrust_state[7:9]
        thrust_direction = np.array(
            [
                np.cos(phi) * np.cos(psi),
                np.sin(phi) * np.cos(psi),
                -np.sin(psi),
            ]
        )
        thrust_vector = result.actual_thrust[-1] * thrust_direction
    else:
        thrust_vector = np.zeros(3, dtype=float)

    print("Final closed-loop state:")
    print(f"  position = {np.array2string(position, precision=6)} m")
    print(f"  |position| = {np.linalg.norm(position):.6f} m")
    print(f"  velocity = {np.array2string(velocity, precision=6)} m/s")
    print(f"  |velocity| = {np.linalg.norm(velocity):.6f} m/s")
    print(f"  thrust vector = {np.array2string(thrust_vector, precision=6)} N")
    print(f"  |thrust vector| = {np.linalg.norm(thrust_vector):.6f} N")
    print(f"  remaining mass = {final_state[Hopper.mass_index]:.6f} kg")


def save_result_mat(result: HopperMPCResult, path: Path = MAT_RESULT_PATH) -> None:
    """Save all data required by the MATLAB publication-style plots."""
    path.parent.mkdir(parents=True, exist_ok=True)
    input_time = result.time[1:]
    data = {
        "time": np.asarray(result.time, dtype=float),
        "input_time": np.asarray(input_time, dtype=float),
        "position": np.asarray(result.states[:3], dtype=float),
        "velocity": np.asarray(result.states[3:6], dtype=float),
        "attitude": np.asarray(result.states[7:9], dtype=float),
        "states": np.asarray(result.states, dtype=float),
        "commanded_inputs": np.asarray(result.commanded_inputs, dtype=float),
        "actual_thrust": np.asarray(result.actual_thrust, dtype=float),
        "solve_time": np.asarray(result.solve_time, dtype=float),
        "minimum_predicted_height_margin": np.asarray(
            result.minimum_predicted_height_margin, dtype=float
        ),
        "minimum_predicted_attitude_lower_margin": np.asarray(
            result.minimum_predicted_attitude_lower_margin, dtype=float
        ),
        "minimum_predicted_attitude_upper_margin": np.asarray(
            result.minimum_predicted_attitude_upper_margin, dtype=float
        ),
        "maximum_predicted_attitude_standard_deviation": np.asarray(
            result.maximum_predicted_attitude_standard_deviation, dtype=float
        ),
        "attitude_chance_constraints_satisfied": np.asarray(
            result.attitude_chance_constraints_satisfied, dtype=bool
        ),
        "position_constraint": np.zeros(1, dtype=float),
        "thrust_lower_constraint": np.asarray(
            THRUST_ORIGINAL_LOWER_BOUND, dtype=float
        ),
        "thrust_upper_constraint": np.asarray(
            THRUST_ORIGINAL_UPPER_BOUND, dtype=float
        ),
        "sample_time": np.asarray(
            result.time[1] - result.time[0] if result.time.size > 1 else np.nan,
            dtype=float,
        ),
        "success": np.asarray(result.success),
        "status": result.status,
    }
    savemat(path, data, do_compression=True)
    print(f"MATLAB data saved: {path.resolve()}")


def plot_result(
    result: HopperMPCResult,
    path: Path = FIGURE_PATH,
    *,
    show: bool = True,
) -> None:
    """Plot state, control, timing, and risk-margin diagnostics."""
    figure, axes = plt.subplots(4, 2, figsize=(13, 15), constrained_layout=True)
    state_time = result.time
    input_time = result.time[1:]

    for index, label in enumerate(("x1", "x2", "x3")):
        axes[0, 0].plot(state_time, result.states[index], label=label)
    axes[0, 0].axhline(0.0, color="black", linewidth=0.8)
    axes[0, 0].set(title="Position", xlabel="Time [s]", ylabel="m")
    axes[0, 0].legend()

    for index, label in enumerate(("v1", "v2", "v3"), start=3):
        axes[0, 1].plot(state_time, result.states[index], label=label)
    axes[0, 1].set(title="Velocity", xlabel="Time [s]", ylabel="m/s")
    axes[0, 1].legend()

    axes[1, 0].plot(state_time, result.states[7], label="phi")
    axes[1, 0].plot(state_time, result.states[8], label="psi")
    if result.commanded_inputs.shape[1]:
        axes[1, 0].step(input_time, result.commanded_inputs[1], where="post", label="phi_com")
        axes[1, 0].step(input_time, result.commanded_inputs[2], where="post", label="psi_com")
    axes[1, 0].set(title="Attitude", xlabel="Time [s]", ylabel="rad")
    axes[1, 0].legend()

    if result.commanded_inputs.shape[1]:
        axes[1, 1].step(input_time, result.commanded_inputs[0], where="post", label="command")
        axes[1, 1].plot(
            input_time,
            result.actual_thrust,
            alpha=0.7,
            label="equivalent interval-average",
        )
    axes[1, 1].axhline(
        THRUST_ORIGINAL_LOWER_BOUND,
        color="black",
        linestyle="--",
        linewidth=0.8,
    )
    axes[1, 1].axhline(
        THRUST_ORIGINAL_UPPER_BOUND,
        color="black",
        linestyle="--",
        linewidth=0.8,
    )
    axes[1, 1].set(title="Thrust", xlabel="Time [s]", ylabel="N")
    if result.commanded_inputs.shape[1]:
        axes[1, 1].legend()

    if result.solve_time.size:
        axes[2, 0].plot(np.arange(result.solve_time.size) * (state_time[1] if state_time.size > 1 else 0.05), result.solve_time)
    axes[2, 0].set(title="MPC solve() time", xlabel="Time [s]", ylabel="s")

    if result.minimum_predicted_height_margin.size:
        axes[2, 1].plot(input_time, result.minimum_predicted_height_margin)
    axes[2, 1].axhline(0.0, color="black", linestyle="--", linewidth=0.8)
    axes[2, 1].set(
        title="Minimum predicted height-risk margin",
        xlabel="Time [s]",
        ylabel="normalized height",
    )

    if result.minimum_predicted_attitude_lower_margin.shape[1]:
        axes[3, 0].plot(
            input_time,
            result.minimum_predicted_attitude_lower_margin[0],
            label="phi lower",
        )
        axes[3, 0].plot(
            input_time,
            result.minimum_predicted_attitude_lower_margin[1],
            label="psi lower",
        )
    if result.minimum_predicted_attitude_upper_margin.shape[1]:
        axes[3, 0].plot(
            input_time,
            result.minimum_predicted_attitude_upper_margin[0],
            linestyle="--",
            label="phi upper",
        )
        axes[3, 0].plot(
            input_time,
            result.minimum_predicted_attitude_upper_margin[1],
            linestyle="--",
            label="psi upper",
        )
    axes[3, 0].axhline(0.0, color="black", linestyle="--", linewidth=0.8)
    axes[3, 0].set(
        title="Minimum predicted attitude chance margins",
        xlabel="Time [s]",
        ylabel="rad",
    )
    axes[3, 0].legend()

    if result.maximum_predicted_attitude_standard_deviation.shape[1]:
        axes[3, 1].plot(
            input_time,
            result.maximum_predicted_attitude_standard_deviation[0],
            label="sigma_phi",
        )
        axes[3, 1].plot(
            input_time,
            result.maximum_predicted_attitude_standard_deviation[1],
            label="sigma_psi",
        )
    axes[3, 1].set(
        title="Maximum predicted attitude standard deviation",
        xlabel="Time [s]",
        ylabel="rad",
    )
    axes[3, 1].legend()

    figure.suptitle(f"PCE--Koopman MPC: {result.status}")
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, format="png", dpi=180)
    print(f"Closed-loop figure saved: {path.resolve()}")
    if show:
        plt.show()
    else:
        plt.close(figure)


def _parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-steps", type=int, default=300)
    parser.add_argument("--trajectories", type=int, default=1000)
    parser.add_argument("--random-seed", type=int, default=42)
    parser.add_argument("--max-time", type=float, default=MAXIMUM_RUN_TIME)
    parser.add_argument("--no-show", action="store_true")
    return parser.parse_args()


def main() -> HopperMPCResult:
    """Execute model fitting, closed-loop simulation, saving, and plotting."""
    arguments = _parse_arguments()
    sample_time = 0.05
    training_hopper = Hopper(
        sample_time=sample_time,
        final_time=arguments.training_steps * sample_time,
        random_seed=arguments.random_seed,
    )
    model, learned_model = train_koopman_model(
        training_hopper,
        training_steps=arguments.training_steps,
        trajectories=arguments.trajectories,
        random_seed=arguments.random_seed,
    )
    plant = Hopper(
        sample_time=sample_time,
        final_time=arguments.max_time,
        random_seed=arguments.random_seed,
    )
    result = run_closed_loop(plant, model, learned_model)
    print_final_state(result)
    save_result(result)
    save_result_mat(result)
    plot_result(result, show=not arguments.no_show)

    if result.solve_time.size:
        print(f"MPC solve() time: first={result.solve_time[0]:.6f} s")
    if result.solve_time.size > 1:
        repeated = result.solve_time[1:]
        print(f"MPC solve() time (subsequent): median={np.median(repeated):.6f} s, "
              f"p95={np.percentile(repeated, 95):.6f} s, max={np.max(repeated):.6f} s")
    print(f"Closed-loop status: {result.status}")
    return result


if __name__ == "__main__":
    main()
