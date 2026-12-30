"""Train and validate the stage-2 bilinear PCE--Koopman predictor."""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
from scipy.io import savemat


REPOSITORY_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPOSITORY_ROOT))

from pce_koopman_mpc.training_open_loop import TRAINING_DATASET_PATH, load_or_generate_training_data, train_koopman_model
from pce_koopman_mpc.prediction import rollout_koopman_prediction, rollout_koopman_prediction_in_model_coordinates
from pce_koopman_mpc.koopman import BilinearEDMDResult, KoopmanModel  # noqa: E402
from pce_koopman_mpc.monte_carlo import Monte_Carlo_sim  # noqa: E402
from pce_koopman_mpc.hopper_open_loop import (  # noqa: E402
    initial_statistics_state,
    statistics_state,
)
from pce_koopman_mpc.hopper import Hopper  # noqa: E402
from pce_koopman_mpc.hopper_pce import HopperPCE  # noqa: E402


STATE_NAMES = Hopper.state_names + (
    "std_x1",
    "std_x2",
    "std_x3",
    "std_v1",
    "std_v2",
    "std_v3",
    "std_phi",
    "std_psi",
)
STATE_UNITS = (
    "m",
    "m",
    "m",
    "m/s",
    "m/s",
    "m/s",
    "kg",
    "rad",
    "rad",
    "m",
    "m",
    "m",
    "m/s",
    "m/s",
    "m/s",
    "rad",
    "rad",
)
STATE_GROUPS = (
    ("position mean", slice(0, 3)),
    ("velocity mean", slice(3, 6)),
    ("mass", slice(6, 7)),
    ("attitude", slice(7, 9)),
    ("position std", slice(9, 12)),
    ("velocity std", slice(12, 15)),
    ("attitude std", slice(15, 17)),
)
OUTPUT_DIRECTORY = REPOSITORY_ROOT / "results/02_hopper_open_loop" / ("run_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
MAT_RESULT_PATH = OUTPUT_DIRECTORY / "bilinear_validation_results.mat"


def simulate_comparison(
    hopper: Hopper,
    model: KoopmanModel,
    learned_model: BilinearEDMDResult,
    *,
    samples: int,
    random_seed: int,
    simulation_time: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Roll out bilinear Koopman, PCE, and Monte Carlo under one input."""
    simulation_steps = simulation_time / hopper.sample_time
    if not np.isclose(simulation_steps, round(simulation_steps)):
        raise ValueError("simulation_time must be an integer multiple of sample_time")
    simulation_steps = int(round(simulation_steps))
    if simulation_steps < 1 or simulation_steps > hopper.n_steps:
        raise ValueError(
            f"simulation_time must lie in [{hopper.sample_time}, "
            f"{hopper.final_time}] seconds"
        )

    pce = HopperPCE(hopper)
    coefficients = pce.initial_coefficients()
    pce_state = np.zeros((model.nx, simulation_steps + 1))
    pce_state[:, 0] = initial_statistics_state(hopper)
    physical_inputs = np.column_stack(
        [
            hopper.control_input(step * hopper.sample_time)
            for step in range(simulation_steps)
        ]
    )
    normalized_koopman_state = rollout_koopman_prediction_in_model_coordinates(
        model,
        learned_model,
        pce_state[:, 0],
        physical_inputs,
    )
    koopman_state = model.denormalize_state(normalized_koopman_state)

    monte_carlo = Monte_Carlo_sim(samples, hopper.state_size)
    monte_carlo.MC_initial(hopper.initial_state)
    hopper.reset_rng(random_seed)

    for step in range(simulation_steps):
        control = physical_inputs[:, step]
        coefficients, mean, standard_deviation = pce.dynamics(
            coefficients, control, step
        )
        pce_state[:, step + 1] = statistics_state(mean, standard_deviation)
        monte_carlo.MC_dynamic(control, hopper.dynamics)

    mc_mean, _, mc_std = monte_carlo.MC_ave()
    monte_carlo_state = np.vstack((mc_mean, mc_std[:6, :], mc_std[7:9, :]))
    times = np.arange(simulation_steps + 1) * hopper.sample_time
    return (
        times,
        koopman_state,
        normalized_koopman_state,
        pce_state,
        monte_carlo_state,
    )


def print_error_summary(
    koopman_state: np.ndarray,
    pce_state: np.ndarray,
    monte_carlo_state: np.ndarray,
) -> None:
    """Print rollout RMSE for every physical statistic."""
    koopman_pce_rmse = np.sqrt(np.mean((koopman_state - pce_state) ** 2, axis=1))
    koopman_mc_rmse = np.sqrt(
        np.mean((koopman_state - monte_carlo_state) ** 2, axis=1)
    )
    pce_mc_rmse = np.sqrt(np.mean((pce_state - monte_carlo_state) ** 2, axis=1))
    print("Time-series RMSE")
    print("       state      Bilinear-PCE       Bilinear-MC           PCE-MC")
    for name, kp_error, km_error, pm_error in zip(
        STATE_NAMES, koopman_pce_rmse, koopman_mc_rmse, pce_mc_rmse
    ):
        print(
            f"  {name:>10s}  {kp_error:16.6e}  "
            f"{km_error:16.6e}  {pm_error:16.6e}"
        )


def reference_normalized_rmse(
    estimate: np.ndarray,
    reference: np.ndarray,
) -> np.ndarray:
    """Return component-wise RMSE normalized by reference-trajectory RMS.

    The denominator is the RMS magnitude of the reference trajectory,
    ``sqrt(mean(reference**2))``.  This is a dimensionless relative L2
    trajectory error, rather than a pointwise relative error.
    """
    estimate_array = np.asarray(estimate, dtype=float)
    reference_array = np.asarray(reference, dtype=float)
    if (
        estimate_array.shape != reference_array.shape
        or estimate_array.ndim != 2
    ):
        raise ValueError("estimate and reference arrays must have shape (n, N)")
    if not np.all(np.isfinite(estimate_array)) or not np.all(
        np.isfinite(reference_array)
    ):
        raise ValueError("estimate and reference arrays must contain finite values")

    error_rmse = np.sqrt(np.mean((estimate_array - reference_array) ** 2, axis=1))
    reference_rms = np.sqrt(np.mean(reference_array**2, axis=1))
    if np.any(reference_rms <= np.finfo(float).tiny):
        raise ValueError("reference trajectories must have nonzero RMS values")
    return error_rmse / reference_rms


def grouped_reference_normalized_rmse(
    estimate: np.ndarray,
    reference: np.ndarray,
) -> np.ndarray:
    """Return vector-state NRMSE as a ratio of two component norms."""
    estimate_array = np.asarray(estimate, dtype=float)
    reference_array = np.asarray(reference, dtype=float)
    if (
        estimate_array.shape != reference_array.shape
        or estimate_array.ndim != 2
    ):
        raise ValueError("estimate and reference arrays must have shape (n, N)")
    error_rmse = np.sqrt(np.mean((estimate_array - reference_array) ** 2, axis=1))
    reference_rms = np.sqrt(np.mean(reference_array**2, axis=1))
    grouped_values = []
    for _, state_slice in STATE_GROUPS:
        reference_norm = np.linalg.norm(reference_rms[state_slice])
        if reference_norm <= np.finfo(float).tiny:
            raise ValueError("reference trajectories must have nonzero RMS values")
        grouped_values.append(
            np.linalg.norm(error_rmse[state_slice]) / reference_norm
        )
    return np.asarray(grouped_values)


def print_nrmse_summary(
    koopman_state: np.ndarray,
    pce_state: np.ndarray,
    monte_carlo_state: np.ndarray,
) -> None:
    """Print NRMSE against Monte Carlo and aggregate vector-state entries."""
    koopman_mc_nrmse = grouped_reference_normalized_rmse(
        koopman_state, monte_carlo_state
    )
    pce_mc_nrmse = grouped_reference_normalized_rmse(pce_state, monte_carlo_state)
    print("Reference-normalized NRMSE (Monte Carlo reference)")
    print("             state       Bilinear-MC           PCE-MC")
    for (name, _), koopman_group, pce_group in zip(
        STATE_GROUPS, koopman_mc_nrmse, pce_mc_nrmse
    ):
        print(f"  {name:>16s}  {koopman_group:16.6e}  {pce_group:16.6e}")


def fit_velocity_scale_factors(
    koopman_velocity: np.ndarray,
    true_velocity: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit ``v_koop = k_1 * v_true`` per component without an intercept."""
    koopman = np.asarray(koopman_velocity, dtype=float)
    truth = np.asarray(true_velocity, dtype=float)
    if koopman.shape != truth.shape or koopman.ndim != 2 or koopman.shape[0] != 3:
        raise ValueError("velocity arrays must both have shape (3, N)")
    if koopman.shape[1] < 2:
        raise ValueError("velocity regression requires at least two time samples")
    if not np.all(np.isfinite(koopman)) or not np.all(np.isfinite(truth)):
        raise ValueError("velocity arrays must contain only finite values")

    truth_energy = np.sum(truth * truth, axis=1)
    if np.any(truth_energy <= np.finfo(float).tiny):
        raise ValueError("each true velocity component must have nonzero energy")

    scale_factors = np.sum(truth * koopman, axis=1) / truth_energy
    fitted_velocity = scale_factors[:, None] * truth
    residual_sum_squares = np.sum((koopman - fitted_velocity) ** 2, axis=1)
    total_sum_squares = np.sum(
        (koopman - np.mean(koopman, axis=1, keepdims=True)) ** 2,
        axis=1,
    )
    r_squared = np.full(3, np.nan, dtype=float)
    nonconstant = total_sum_squares > np.finfo(float).tiny
    r_squared[nonconstant] = (
        1.0
        - residual_sum_squares[nonconstant] / total_sum_squares[nonconstant]
    )
    return scale_factors, r_squared


def print_velocity_scale_regression(
    koopman_state: np.ndarray,
    monte_carlo_state: np.ndarray,
) -> None:
    """Print component-wise velocity scale factors and coefficients of determination."""
    scale_factors, r_squared = fit_velocity_scale_factors(
        koopman_state[3:6, :], monte_carlo_state[3:6, :]
    )
    print("Velocity regression: v_koop = k_1 * v_true (zero intercept)")
    print("   component                k_1                R^2")
    for name, scale_factor, coefficient in zip(
        STATE_NAMES[3:6], scale_factors, r_squared
    ):
        print(f"  {name:>10s}  {scale_factor:16.6e}  {coefficient:16.6e}")


def plot_comparison(
    times: np.ndarray,
    koopman_state: np.ndarray,
    pce_state: np.ndarray,
    monte_carlo_state: np.ndarray,
    output: Path,
) -> None:
    """Plot all nine means and eight marginal standard deviations."""
    figure, axes = plt.subplots(6, 3, figsize=(15, 20), sharex=True)
    for index, (name, unit) in enumerate(zip(STATE_NAMES, STATE_UNITS)):
        axis = axes.flat[index]
        axis.plot(
            times,
            koopman_state[index],
            label="Bilinear Koopman",
            linewidth=1.6,
        )
        axis.plot(times, pce_state[index], "--", label="PCE", linewidth=1.5)
        axis.plot(
            times,
            monte_carlo_state[index],
            ":",
            label="Monte Carlo",
            linewidth=1.2,
        )
        axis.set_title(name)
        axis.set_ylabel(unit)
        if index >= 15:
            axis.set_xlabel("time (s)")
        axis.grid(True, alpha=0.35)

    for axis in axes.flat[len(STATE_NAMES) :]:
        axis.set_visible(False)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.974),
        ncol=3,
    )
    figure.suptitle(
        "Bilinear PCE--Koopman validation against PCE and Monte Carlo",
        y=0.997,
    )
    figure.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=160)


def plot_normalized_velocity_comparison(
    times: np.ndarray,
    normalized_koopman_state: np.ndarray,
    normalized_true_state: np.ndarray,
    output: Path,
) -> None:
    """Compare pre-denormalization Koopman velocity with normalized MC mean."""
    figure, axes = plt.subplots(3, 1, figsize=(11, 10), sharex=True)
    for component, axis in enumerate(axes):
        state_index = 3 + component
        axis.plot(
            times,
            normalized_koopman_state[state_index],
            label="Bilinear Koopman (before denormalization)",
            linewidth=1.6,
        )
        axis.plot(
            times,
            normalized_true_state[state_index],
            "--",
            label="Monte Carlo mean (normalized)",
            linewidth=1.5,
        )
        axis.set_title(STATE_NAMES[state_index])
        axis.set_ylabel("normalized velocity")
        axis.grid(True, alpha=0.35)

    axes[-1].set_xlabel("time (s)")
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.99),
        ncol=2,
    )
    figure.suptitle("Bilinear velocity comparison in model coordinates", y=0.945)
    figure.tight_layout(rect=(0.0, 0.0, 1.0, 0.91))
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=160)


def save_comparison_mat(
    times: np.ndarray,
    koopman_state: np.ndarray,
    normalized_koopman_state: np.ndarray,
    pce_state: np.ndarray,
    monte_carlo_state: np.ndarray,
    normalized_true_state: np.ndarray,
    path: Path = MAT_RESULT_PATH,
) -> None:
    """Save all data required by the MATLAB validation plots."""
    path.parent.mkdir(parents=True, exist_ok=True)
    savemat(
        path,
        {
            "time": np.asarray(times, dtype=float),
            "koopman_state": np.asarray(koopman_state, dtype=float),
            "normalized_koopman_state": np.asarray(
                normalized_koopman_state, dtype=float
            ),
            "pce_state": np.asarray(pce_state, dtype=float),
            "monte_carlo_state": np.asarray(monte_carlo_state, dtype=float),
            "normalized_true_state": np.asarray(normalized_true_state, dtype=float),
            "state_names": np.asarray(STATE_NAMES, dtype=object),
            "state_units": np.asarray(STATE_UNITS, dtype=object),
        },
        do_compression=True,
    )
    print(f"MATLAB data saved: {path.resolve()}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-steps", type=int, default=300)
    parser.add_argument("--trajectories", type=int, default=1000)
    parser.add_argument("--samples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--simulation-time",
        type=float,
        default=10.0,
        help="comparison simulation duration in seconds (default: 10)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=(
            OUTPUT_DIRECTORY / "hopper_pce_koopman_bilinear_validation.png"
        ),
    )
    parser.add_argument(
        "--normalized-velocity-output",
        type=Path,
        default=(
            OUTPUT_DIRECTORY / "hopper_pce_koopman_bilinear_normalized_velocity.png"
        ),
    )
    parser.add_argument("--no-show", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    hopper = Hopper(monte_carlo_samples=args.samples, random_seed=args.seed)
    model, learned_model = train_koopman_model(
        hopper,
        training_steps=args.training_steps,
        trajectories=args.trajectories,
        random_seed=args.seed,
    )
    results = simulate_comparison(
        hopper,
        model,
        learned_model,
        samples=args.samples,
        random_seed=args.seed,
        simulation_time=args.simulation_time,
    )
    (
        times,
        koopman_state,
        normalized_koopman_state,
        pce_state,
        monte_carlo_state,
    ) = results
    print_error_summary(koopman_state, pce_state, monte_carlo_state)
    print_nrmse_summary(koopman_state, pce_state, monte_carlo_state)
    print_velocity_scale_regression(koopman_state, monte_carlo_state)
    normalized_true_state = model.normalize_state(monte_carlo_state)
    save_comparison_mat(
        times,
        koopman_state,
        normalized_koopman_state,
        pce_state,
        monte_carlo_state,
        normalized_true_state,
    )
    plot_comparison(
        times, koopman_state, pce_state, monte_carlo_state, args.output
    )
    plot_normalized_velocity_comparison(
        times,
        normalized_koopman_state,
        normalized_true_state,
        args.normalized_velocity_output,
    )
    print(f"figure: {args.output.resolve()}")
    print(
        "normalized velocity figure: "
        f"{args.normalized_velocity_output.resolve()}"
    )
    if args.no_show:
        plt.close("all")
    else:
        plt.show()


if __name__ == "__main__":
    main()
