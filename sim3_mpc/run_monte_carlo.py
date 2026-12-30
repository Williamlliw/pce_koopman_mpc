"""VS Code entry point for the PCE-NMPC / Koopman Monte Carlo experiment.

Edit the parameters in the configuration block below and press "Run Python
File" in VS Code.  The script writes one MATLAB file containing raw trial
data, means, sample variances, solver times, and terminal status information.
If a controller fails, its partial trajectory is kept only in memory long
enough to record the failure state; no partial trajectory is written.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import datetime
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from scipy.io import savemat

REPOSITORY_ROOT = Path(__file__).resolve().parent.parent
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from pce_koopman_mpc.environment import HopperEnvironment  # noqa: E402
from pce_koopman_mpc.koopman_adapter import KoopmanControllerAdapter  # noqa: E402
from baselines.pce_nmpc_controller import PceNmpcController  # noqa: E402
from sim3_mpc.single_trial import SingleTrialResult, run_single_trial  # noqa: E402
from pce_koopman_mpc import training_closed_loop as koopman_sim  # noqa: E402
from pce_koopman_mpc.hopper import Hopper  # noqa: E402


# ============================================================================
# Edit this block before running from VS Code.
# ============================================================================
MONTE_CARLO_TRIALS = 1000
BASE_SEED = 42
MAX_SIMULATION_TIME_S = 100.0
SAMPLE_TIME_S = 0.05

# Number of parallel Python worker processes.  Start with 1 or 2 because each
# worker owns a CasADi/IPOPT problem and can use substantial memory.
PARALLEL_WORKERS = 4

TRAINING_STEPS = 300
TRAINING_TRAJECTORIES = 1000
PREDICTION_HORIZON = 40
POSITION_TOLERANCE_M = 2.0

OUTPUT_DIRECTORY = (
    REPOSITORY_ROOT
    / "results"
    / "03_hopper_closed_loop"
    / ("run_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
)
MAT_FILENAME = "pce_nmpc_koopman_monte_carlo.mat"


@dataclass(frozen=True)
class TrialPair:
    trial_id: int
    seed: int
    koopman: SingleTrialResult | None
    pce_nmpc: SingleTrialResult | None
    exception: str = ""


def initial_state() -> np.ndarray:
    return np.array(
        [800.0, 0.5, 200.0, 0.0, 0.0, 0.0, 450.0, np.pi / 2.0, 0.0]
    )


def build_plant(*, max_time: float, seed: int) -> Hopper:
    return Hopper(
        initial_mass=450.0,
        specific_impulse=300.0,
        lunar_gravity=1.62,
        earth_gravity=9.81,
        attitude_time_constant=0.2,
        thrust_noise_std=60.0,
        pitch_noise_std=0.1,
        yaw_noise_std=0.1,
        sample_time=SAMPLE_TIME_S,
        final_time=max_time,
        random_seed=seed,
    )


def simulate_one_trial(trial_id: int) -> TrialPair:
    """Worker-safe simulation function; no worker writes result files."""
    seed = BASE_SEED + int(trial_id)
    try:
        x0 = initial_state()
        steps = int(round(MAX_SIMULATION_TIME_S / SAMPLE_TIME_S))
        disturbances = np.random.default_rng(seed).standard_normal((steps, 3))
        previous_control = np.array([729.0, np.pi / 2.0, 0.0])

        training_plant = build_plant(
            max_time=TRAINING_STEPS * SAMPLE_TIME_S,
            seed=BASE_SEED,
        )
        model, learned_model = koopman_sim.train_koopman_model(
            training_plant,
            training_steps=TRAINING_STEPS,
            trajectories=TRAINING_TRAJECTORIES,
            random_seed=BASE_SEED,
        )

        koopman_plant = build_plant(max_time=MAX_SIMULATION_TIME_S, seed=seed)
        koopman_result = run_single_trial(
            HopperEnvironment(koopman_plant),
            KoopmanControllerAdapter(
                model,
                learned_model,
                koopman_plant,
                horizon=PREDICTION_HORIZON,
            ),
            initial_state=x0,
            process_standard_normals=disturbances,
            trial_id=trial_id,
            seed=seed,
            previous_control=previous_control,
            position_tolerance_m=POSITION_TOLERANCE_M,
            stop_on_position_tolerance=False,
            algorithm="pce_koopman_mpc",
        )

        pce_plant = build_plant(max_time=MAX_SIMULATION_TIME_S, seed=seed)
        pce_controller_plant = build_plant(
            max_time=PREDICTION_HORIZON * SAMPLE_TIME_S,
            seed=seed,
        )
        pce_result = run_single_trial(
            HopperEnvironment(pce_plant),
            PceNmpcController(
                pce_controller_plant,
                horizon=PREDICTION_HORIZON,
                kappa=1.96,
                position_tolerance_m=POSITION_TOLERANCE_M,
            ),
            initial_state=x0,
            process_standard_normals=disturbances,
            trial_id=trial_id,
            seed=seed,
            previous_control=previous_control,
            position_tolerance_m=POSITION_TOLERANCE_M,
            stop_on_position_tolerance=False,
            algorithm="pce_nmpc",
        )
        return TrialPair(trial_id, seed, koopman_result, pce_result)
    except Exception as error:  # preserve the failed trial in the MAT file
        return TrialPair(trial_id, seed, None, None, f"{type(error).__name__}: {error}")


def _sample_variance(values: np.ndarray) -> np.ndarray:
    """Sample variance along trial axis, ignoring NaN padding."""
    count = np.sum(np.isfinite(values), axis=0)
    mean = np.nanmean(values, axis=0)
    centered = np.where(np.isfinite(values), values - mean, 0.0)
    denominator = np.maximum(count - 1, 1)
    variance = np.sum(centered**2, axis=0) / denominator
    return np.where(count >= 2, variance, np.nan)


def _allocate_trial_arrays(trials: int, steps: int) -> dict[str, np.ndarray]:
    state_shape = (trials, steps + 1)
    input_shape = (trials, steps)
    arrays = {
        "position": np.full((trials, steps + 1, 3), np.nan),
        "velocity": np.full((trials, steps + 1, 3), np.nan),
        "attitude": np.full((trials, steps + 1, 2), np.nan),
        "mass": np.full(state_shape, np.nan),
        "commanded_thrust": np.full(input_shape, np.nan),
        "actual_thrust": np.full(input_shape, np.nan),
        "commanded_attitude": np.full((trials, steps, 2), np.nan),
        "objective": np.full(input_shape, np.nan),
        "height_risk_margin": np.full(input_shape, np.nan),
        "attitude_lower_margin": np.full((trials, steps, 2), np.nan),
        "attitude_upper_margin": np.full((trials, steps, 2), np.nan),
        "maximum_predicted_attitude_standard_deviation": np.full(
            (trials, steps, 2), np.nan
        ),
        "attitude_chance_constraints_satisfied": np.full(input_shape, np.nan),
        "mpc_solve_time": np.full(input_shape, np.nan),
    }
    return arrays


def _insert_result(arrays: dict[str, np.ndarray], trial_id: int, result: SingleTrialResult) -> None:
    state_count = result.true_states.shape[1]
    input_count = result.commanded_inputs.shape[1]
    arrays["position"][trial_id, :state_count] = result.true_states[:3].T
    arrays["velocity"][trial_id, :state_count] = result.true_states[3:6].T
    arrays["mass"][trial_id, :state_count] = result.true_states[6]
    arrays["attitude"][trial_id, :state_count] = result.true_states[7:9].T
    if input_count:
        arrays["commanded_thrust"][trial_id, :input_count] = result.commanded_inputs[0]
        arrays["commanded_attitude"][trial_id, :input_count] = result.commanded_inputs[1:3].T
        arrays["actual_thrust"][trial_id, :input_count] = result.actual_thrust
        arrays["objective"][trial_id, :input_count] = result.objectives
        arrays["height_risk_margin"][trial_id, :input_count] = result.minimum_height_risk_margin_m
        arrays["attitude_lower_margin"][trial_id, :input_count] = (
            result.minimum_attitude_lower_margin_rad
        )
        arrays["attitude_upper_margin"][trial_id, :input_count] = (
            result.minimum_attitude_upper_margin_rad
        )
        arrays["maximum_predicted_attitude_standard_deviation"][
            trial_id, :input_count
        ] = result.maximum_predicted_attitude_standard_deviation_rad
        arrays["attitude_chance_constraints_satisfied"][
            trial_id, :input_count
        ] = result.attitude_chance_constraints_satisfied
        arrays["mpc_solve_time"][trial_id, :input_count] = result.solve_time_s


def _add_statistics(mat: dict, prefix: str, arrays: dict[str, np.ndarray]) -> None:
    for name, values in arrays.items():
        mat[f"{prefix}_{name}"] = values
        mat[f"{prefix}_{name}_mean"] = np.nanmean(values, axis=0)
        mat[f"{prefix}_{name}_variance"] = _sample_variance(values)


def _failure_record(result: SingleTrialResult, algorithm: str) -> dict:
    """Return failure metadata without retaining the partial trajectory."""
    return {
        "algorithm": algorithm,
        "trial_id": int(result.trial_id),
        "seed": int(result.seed),
        "status": str(result.status),
        "failure_reason": str(result.failure_reason),
        "failure_step": int(max(result.true_states.shape[1] - 1, 0)),
        "state": np.asarray(result.true_states[:, -1], dtype=float).tolist(),
    }


def save_mat_results(pairs: list[TrialPair], output_path: Path) -> None:
    trials = len(pairs)
    steps = int(round(MAX_SIMULATION_TIME_S / SAMPLE_TIME_S))
    koopman_arrays = _allocate_trial_arrays(trials, steps)
    pce_arrays = _allocate_trial_arrays(trials, steps)
    success = {"pce_koopman_mpc": np.zeros(trials, dtype=bool), "pce_nmpc": np.zeros(trials, dtype=bool)}
    status_code = {"pce_koopman_mpc": np.zeros(trials, dtype=np.int32), "pce_nmpc": np.zeros(trials, dtype=np.int32)}
    terminal_error = {"pce_koopman_mpc": np.full(trials, np.nan), "pce_nmpc": np.full(trials, np.nan)}
    failure_reason = [pair.exception for pair in pairs]
    failure_records: list[dict] = []
    failed_trial_ids: set[int] = set()

    def insert(
        prefix: str,
        result: SingleTrialResult | None,
        arrays: dict[str, np.ndarray],
        trial_id: int,
        *,
        save_trajectory: bool,
    ) -> None:
        if result is None:
            status_code[prefix][trial_id] = 4
            return
        if result.failure_reason:
            # Keep the complete trial row as NaN.  The partial trajectory is
            # intentionally not included in the Monte Carlo result file.
            status_code[prefix][trial_id] = 3
            terminal_error[prefix][trial_id] = float(
                np.linalg.norm(result.true_states[:3, -1])
            )
            failure_records.append(_failure_record(result, prefix))
            failed_trial_ids.add(int(trial_id))
            return
        if not save_trajectory:
            # Match run_batch.py: if either controller fails, discard the
            # whole paired trial rather than retaining the other trajectory.
            status_code[prefix][trial_id] = 5
            return
        _insert_result(arrays, trial_id, result)
        success[prefix][trial_id] = result.success
        status_code[prefix][trial_id] = (
            1 if result.success else 3 if result.failure_reason else 2
        )
        terminal_error[prefix][trial_id] = float(np.linalg.norm(result.true_states[:3, -1]))

    for pair in pairs:
        pair_failed = bool(
            pair.exception
            or (pair.koopman is not None and pair.koopman.failure_reason)
            or (pair.pce_nmpc is not None and pair.pce_nmpc.failure_reason)
        )
        insert(
            "pce_koopman_mpc",
            pair.koopman,
            koopman_arrays,
            pair.trial_id,
            save_trajectory=not pair_failed,
        )
        insert(
            "pce_nmpc",
            pair.pce_nmpc,
            pce_arrays,
            pair.trial_id,
            save_trajectory=not pair_failed,
        )
        if pair.exception:
            failure_records.append(
                {
                    "algorithm": "worker",
                    "trial_id": int(pair.trial_id),
                    "seed": int(pair.seed),
                    "status": "worker_exception",
                    "failure_reason": str(pair.exception),
                    "failure_step": -1,
                    "state": None,
                }
            )
            failed_trial_ids.add(int(pair.trial_id))

    time = np.arange(steps + 1, dtype=float) * SAMPLE_TIME_S
    input_time = np.arange(steps, dtype=float) * SAMPLE_TIME_S
    mat = {
        "time_s": time,
        "input_time_s": input_time,
        "trial_id": np.arange(trials, dtype=np.int32),
        "trial_seed": np.arange(BASE_SEED, BASE_SEED + trials, dtype=np.int32),
        "sample_time_s": np.asarray(SAMPLE_TIME_S),
        "maximum_simulation_time_s": np.asarray(MAX_SIMULATION_TIME_S),
        "position_tolerance_m": np.asarray(POSITION_TOLERANCE_M),
        "prediction_horizon": np.asarray(PREDICTION_HORIZON, dtype=np.int32),
        "pce_koopman_mpc_success": success["pce_koopman_mpc"],
        "pce_nmpc_success": success["pce_nmpc"],
        "pce_koopman_mpc_status_code": status_code["pce_koopman_mpc"],
        "pce_nmpc_status_code": status_code["pce_nmpc"],
        "pce_koopman_mpc_terminal_position_error_m": terminal_error["pce_koopman_mpc"],
        "pce_nmpc_terminal_position_error_m": terminal_error["pce_nmpc"],
        "exception_messages": np.asarray(failure_reason, dtype=object),
        "failed_trial_ids": np.asarray(sorted(failed_trial_ids), dtype=np.int32),
        "failure_count": np.asarray(len(failure_records), dtype=np.int32),
        "failure_records_json": np.asarray(
            [json.dumps(record, ensure_ascii=False) for record in failure_records],
            dtype=object,
        ),
    }
    _add_statistics(mat, "pce_koopman_mpc", koopman_arrays)
    _add_statistics(mat, "pce_nmpc", pce_arrays)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    savemat(output_path, mat, do_compression=True)


def main() -> None:
    if MONTE_CARLO_TRIALS < 1:
        raise ValueError("MONTE_CARLO_TRIALS must be positive")
    if PARALLEL_WORKERS < 1:
        raise ValueError("PARALLEL_WORKERS must be positive")
    if not np.isclose(MAX_SIMULATION_TIME_S / SAMPLE_TIME_S, round(MAX_SIMULATION_TIME_S / SAMPLE_TIME_S)):
        raise ValueError("MAX_SIMULATION_TIME_S must be a multiple of SAMPLE_TIME_S")

    started = perf_counter()
    trial_ids = list(range(MONTE_CARLO_TRIALS))
    if PARALLEL_WORKERS == 1:
        pairs = [simulate_one_trial(trial_id) for trial_id in trial_ids]
    else:
        with ProcessPoolExecutor(max_workers=PARALLEL_WORKERS) as executor:
            pairs = list(executor.map(simulate_one_trial, trial_ids))
    pairs.sort(key=lambda pair: pair.trial_id)

    output_path = OUTPUT_DIRECTORY / MAT_FILENAME
    save_mat_results(pairs, output_path)
    failed_trial_ids = {
        pair.trial_id
        for pair in pairs
        if pair.exception
        or (pair.koopman is not None and pair.koopman.failure_reason)
        or (pair.pce_nmpc is not None and pair.pce_nmpc.failure_reason)
    }
    print(f"MAT file: {output_path.resolve()}")
    print(f"trials: {MONTE_CARLO_TRIALS}")
    print(f"parallel workers: {PARALLEL_WORKERS}")
    print(f"failed trials skipped from trajectory arrays: {len(failed_trial_ids)}")
    print(f"elapsed time [s]: {perf_counter() - started:.3f}")
    print("Monte Carlo finished")


if __name__ == "__main__":
    main()
