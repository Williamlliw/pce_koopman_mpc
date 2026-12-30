"""Degree-two process-noise PCE, statistical EDMD, and MC comparison.

Run with E:/anaconda3/envs/mpc_20250501/python.exe. Outputs are written to
results/01_vdp. Training defaults to 1000 trajectories, reusing the saved cache.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import sys
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pce_koopman_mpc.vdp.quadratic_pce import QuadraticVanDerPolPCE
from pce_koopman_mpc.vdp.statistical_koopman import (StatisticalKoopman,
    StandardDeviationCoordinates, variances_to_standard_deviations)
from pce_koopman_mpc.vdp.dynamics import simulate
from pce_koopman_mpc.koopman import KoopmanModel


MU = 1.0
NOISE_STD = 0.1
DT = 0.05
SEED = 42
PCE_DEGREE = 2
TRAIN_TRAJECTORIES = 1000
TRAIN_STEPS = 60
TEST_STEPS = 60
MC_TRAJECTORIES = 1000
TEST_INITIAL = (1.0, 0.3)
INITIAL_RANGE = (-1.0, 1.0)
N_RBF = 80
X1_VARIANCE_RANGE = (0.0, 0.14)
X2_VARIANCE_RANGE = (0.0, 0.17)
X1_STD_RANGE = (0.0, 0.31)
X2_STD_RANGE = (0.0, 0.34)
CACHE_STATISTIC_NAMES = ("x1_mean", "x1_variance", "x2_mean", "x2_variance")
STATISTIC_NAMES = ("x1_mean", "x1_std", "x2_mean", "x2_std")
SYSTEM_ID = "vanderpol_additive_process_noise_hermite_p2_v1"


def configuration(train_trajectories: int, train_steps: int) -> dict:
    return dict(system_id=SYSTEM_ID, mu=MU, noise_std=NOISE_STD, dt=DT,
                seed=SEED, pce_degree=PCE_DEGREE,
                train_trajectories=train_trajectories, train_steps=train_steps,
                initial_range=INITIAL_RANGE, statistic_names=CACHE_STATISTIC_NAMES)


def load_or_generate_training(root: Path, count: int, steps: int) -> tuple[np.ndarray, np.ndarray, Path]:
    if count < 1 or steps < 1:
        raise ValueError("positive training count and steps required")
    path = root / f"training_pce_stats_p2_{count}x{steps}.npz"
    config = configuration(count, steps)
    if path.exists():
        with np.load(path, allow_pickle=False) as saved:
            if json.loads(str(saved["config_json"])) != json.loads(json.dumps(config)):
                raise ValueError(f"incompatible training cache: {path}")
            initials = saved["initials"]
            statistics = saved["statistics"]
        if initials.shape != (count, 2) or statistics.shape != (count, steps + 1, 4):
            raise ValueError(f"training cache has incorrect dimensions: {path}")
        print(f"Reused {count} complete PCE training trajectories: {path}", flush=True)
        return initials, statistics, path

    rng = np.random.default_rng(SEED)
    initials = rng.uniform(*INITIAL_RANGE, size=(count, 2))
    started = perf_counter()
    statistics = np.empty((count, steps + 1, 4))
    pce = QuadraticVanDerPolPCE(MU, NOISE_STD, DT)
    for start in range(0, count, 500):
        stop = min(start + 500, count)
        statistics[start:stop] = pce.simulate(initials[start:stop], steps)
        if stop % 1000 == 0 or stop == count:
            print(f"PCE training trajectories: {stop}/{count}", flush=True)
    if not np.isfinite(statistics).all():
        raise FloatingPointError("PCE training statistics contain nonfinite values")
    np.savez_compressed(path, initials=initials, statistics=statistics,
                        times=np.arange(steps + 1) * DT,
                        config_json=json.dumps(config, ensure_ascii=False))
    print(f"Generated {count} complete PCE trajectories in {perf_counter()-started:.2f} s: {path}", flush=True)
    return initials, statistics, path


def find_residual_results(root: Path, explicit: Path | None) -> Path | None:
    if explicit is not None:
        return explicit
    matches = sorted((ROOT / "results/01_vdp").glob("results_20*/results.npz"))
    return matches[-1] if matches else None


def propagate_residual_reference(saved: np.lib.npyio.NpzFile) -> tuple[np.ndarray, np.ndarray]:
    """Use a saved residual Koopman model at the current test initial state."""
    initial = np.repeat(np.asarray(TEST_INITIAL, dtype=float)[:, None], MC_TRAJECTORIES, axis=1)
    rng = np.random.default_rng(SEED)
    truth = simulate(initial, TEST_STEPS, rng)
    mc = np.column_stack((truth.mean(axis=2)[:, 0], truth.var(axis=2)[:, 0],
                          truth.mean(axis=2)[:, 1], truth.var(axis=2)[:, 1]))

    centers = saved["centers"]
    matrix = saved["A"]
    residual_mean = saved["residual_mean"]
    residual_covariance = saved["residual_covariance"]
    if centers.shape[0] != 2 or matrix.shape != (centers.shape[1] + 2,) * 2:
        raise ValueError("saved residual Koopman dimensions are incompatible")
    if residual_mean.shape != (matrix.shape[0],) or residual_covariance.shape != matrix.shape:
        raise ValueError("saved residual noise dimensions are incompatible")
    model = KoopmanModel(nx=2, ny=2, nu=1, n_rbf=centers.shape[1],
                         rbf_type="thinplate", state_range=INITIAL_RANGE,
                         input_range=(-1.0, 1.0), random_seed=SEED)
    model.centers = centers.copy()
    covariance = (residual_covariance + residual_covariance.T) / 2.0
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    tolerance = 100 * len(eigenvalues) * np.finfo(float).eps * max(1.0, np.max(np.abs(eigenvalues)))
    if eigenvalues.min() < -tolerance:
        raise ValueError("saved residual covariance is not positive semidefinite")
    noise_factor = eigenvectors * np.sqrt(np.maximum(eigenvalues, 0.0))[None, :]
    lifted = model.lift(initial)
    estimate = np.empty((TEST_STEPS + 1, 2, MC_TRAJECTORIES))
    for k in range(TEST_STEPS + 1):
        estimate[k] = lifted[:2]
        if k < TEST_STEPS:
            lifted = matrix @ lifted
            lifted += residual_mean[:, None] + noise_factor @ rng.standard_normal(lifted.shape)
    residual = np.column_stack((estimate.mean(axis=2)[:, 0], estimate.var(axis=2)[:, 0],
                                estimate.mean(axis=2)[:, 1], estimate.var(axis=2)[:, 1]))
    return mc, residual


def reference_mc(root: Path, explicit: Path | None, times: np.ndarray):
    path = find_residual_results(root, explicit)
    if path is not None:
        with np.load(path, allow_pickle=False) as saved:
            matching = (np.isclose(float(saved["mu"]), MU)
                        and np.isclose(float(saved["noise_std"]), NOISE_STD)
                        and np.isclose(float(saved["dt"]), DT)
                        and np.array_equal(saved["time"], times)
                        and int(saved["mc_trajectories"]) == MC_TRAJECTORIES)
            if not matching:
                raise ValueError(f"residual experiment settings do not match: {path}")
            saved_initial = saved["truth"][0]
            saved_koopman_initial = saved["koopman"][0]
            requested_initial = np.asarray(TEST_INITIAL, dtype=float)[:, None]
            same_initial = (np.array_equal(saved_initial, np.broadcast_to(requested_initial, saved_initial.shape))
                            and np.array_equal(saved_koopman_initial,
                                               np.broadcast_to(requested_initial, saved_koopman_initial.shape)))
            if same_initial:
                mc = np.column_stack((saved["truth_mean"][:, 0], saved["truth_variance"][:, 0],
                                      saved["truth_mean"][:, 1], saved["truth_variance"][:, 1]))
                residual = np.column_stack((saved["koopman_mean"][:, 0], saved["koopman_variance"][:, 0],
                                            saved["koopman_mean"][:, 1], saved["koopman_variance"][:, 1]))
            else:
                mc, residual = propagate_residual_reference(saved)
            residual_train_steps = int(saved["training_steps"])
        if same_initial:
            print(f"Used MC and residual Koopman from {path}", flush=True)
        else:
            print(f"Saved MC initial differs from TEST_INITIAL={TEST_INITIAL}; "
                  f"regenerated MC and residual Koopman using model from {path}", flush=True)
        return mc, residual, str(path), residual_train_steps, ("repropagated" if not same_initial else "reused")

    rng = np.random.default_rng(SEED)
    initial = np.repeat(np.array(TEST_INITIAL, dtype=float)[:, None], MC_TRAJECTORIES, axis=1)
    truth = simulate(initial, TEST_STEPS, rng)
    mc = np.column_stack((truth.mean(axis=2)[:, 0], truth.var(axis=2)[:, 0],
                          truth.mean(axis=2)[:, 1], truth.var(axis=2)[:, 1]))
    print("No residual result found; generated independent MC reference", flush=True)
    return mc, None, "", None, "sde_only"


def error_summary(estimate: np.ndarray, reference: np.ndarray) -> dict:
    error = np.abs(estimate - reference)
    return dict(mae=error.mean(axis=0).tolist(), max_error=error.max(axis=0).tolist())


def make_plots(directory: Path, times: np.ndarray, mc: np.ndarray, pce: np.ndarray,
               rollout: np.ndarray, one_step: np.ndarray, residual: np.ndarray | None) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), sharex=True)
    for j, ax in enumerate(axes.flat):
        ax.plot(times, mc[:, j], label="SDE MC", linewidth=2)
        ax.plot(times, pce[:, j], label="PCE", linewidth=2)
        ax.plot(times, rollout[:, j], label="PCE-Koopman rollout", linestyle="--")
        if residual is not None:
            ax.plot(times, residual[:, j], label="Residual Koopman MC", linestyle=":")
        ax.set_title(STATISTIC_NAMES[j])
        ax.grid(True, alpha=0.3)
    for ax in axes[-1]:
        ax.set_xlabel("Time (s)")
    axes[0, 0].legend()
    fig.tight_layout()
    fig.savefig(directory / "mean_std_comparison.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(13, 8), sharex=True)
    for j, ax in enumerate(axes.flat):
        ax.plot(times[1:], pce[1:, j], label="PCE")
        ax.plot(times[1:], one_step[:, j], label="Koopman one step", linestyle="--")
        ax.set_title(STATISTIC_NAMES[j])
        ax.grid(True, alpha=0.3)
    for ax in axes[-1]:
        ax.set_xlabel("Time (s)")
    axes[0, 0].legend()
    fig.tight_layout()
    fig.savefig(directory / "one_step_comparison.png", dpi=180)
    plt.close(fig)


def run(train_trajectories: int = TRAIN_TRAJECTORIES, train_steps: int = TRAIN_STEPS,
        residual_results: Path | None = None) -> Path:
    root = Path(__file__).resolve().parent
    times = np.arange(TEST_STEPS + 1) * DT
    _, train_stats, cache = load_or_generate_training(root, train_trajectories, train_steps)
    coordinates = StandardDeviationCoordinates(X1_STD_RANGE, X2_STD_RANGE)
    train_stats = variances_to_standard_deviations(train_stats)
    normalized_stds = coordinates.normalize(train_stats)[..., [1, 3]]
    current = coordinates.normalize(train_stats[:, :-1].reshape(-1, 4)).T
    following = coordinates.normalize(train_stats[:, 1:].reshape(-1, 4)).T
    koopman = StatisticalKoopman(N_RBF, SEED)
    started = perf_counter()
    residual_norm = (koopman.fit_batched(current, following)
                     if train_trajectories > 1000 else koopman.fit(current, following))
    fit_seconds = perf_counter() - started

    pce = variances_to_standard_deviations(QuadraticVanDerPolPCE(MU, NOISE_STD, DT).simulate(
        np.array([TEST_INITIAL]), TEST_STEPS)[0])
    rollout = coordinates.denormalize(koopman.rollout(coordinates.normalize(pce[0]), TEST_STEPS))
    one_step = coordinates.denormalize(koopman.one_step(
        coordinates.normalize(pce[:-1]).T).T)
    mc, residual, residual_source, residual_train_steps, residual_reference_mode = reference_mc(
        root, residual_results, times)
    mc = variances_to_standard_deviations(mc)
    if residual is not None:
        residual = variances_to_standard_deviations(residual)
    if residual_train_steps is not None and residual_train_steps != train_steps:
        print(f"Training horizon differs: PCE {train_steps} steps, residual Koopman "
              f"{residual_train_steps} steps", flush=True)

    output = ROOT / "results/01_vdp" / ("four_stat_run_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
    output.mkdir(parents=True)
    config = dict(configuration(train_trajectories, train_steps), test_initial=TEST_INITIAL,
                  test_steps=TEST_STEPS, mc_trajectories=MC_TRAJECTORIES,
                  n_rbf=N_RBF, rbf_center_range=INITIAL_RANGE,
                  center_generation="seeded_uniform_for_state_dimension_and_rbf_count",
                  x1_std_range=X1_STD_RANGE, x2_std_range=X2_STD_RANGE,
                  statistic_names=("x1_mean", "x1_std", "x2_mean", "x2_std"),
                  training_cache_statistics="mean and variance; converted to standard deviation before EDMD",
                  constant_mode="fixed", residual_source=residual_source,
                  residual_reference_mode=residual_reference_mode,
                  residual_train_steps=residual_train_steps,
                  edmd_fit_mode="batched" if train_trajectories > 1000 else "full",
                  training_cache=str(cache))
    metrics = dict(pce_vs_mc=error_summary(pce, mc),
                   rollout_vs_pce=error_summary(rollout, pce),
                   rollout_vs_mc=error_summary(rollout, mc),
                   one_step_vs_pce=error_summary(one_step, pce[1:]),
                   negative_rollout_std_counts=np.sum(rollout[:, [1, 3]] < 0, axis=0).tolist(),
                   negative_one_step_std_counts=np.sum(one_step[:, [1, 3]] < 0, axis=0).tolist(),
                   negative_rollout_std_times_x1=times[rollout[:, 1] < 0].tolist(),
                   negative_rollout_std_times_x2=times[rollout[:, 3] < 0].tolist(),
                   negative_one_step_std_times_x1=times[1:][one_step[:, 1] < 0].tolist(),
                   negative_one_step_std_times_x2=times[1:][one_step[:, 3] < 0].tolist(),
                   training_std_inside_normalized_range=np.mean(
                       np.abs(normalized_stds) <= 1.0, axis=(0, 1)).tolist(),
                   training_std_normalized_max=np.max(
                       normalized_stds, axis=(0, 1)).tolist(),
                   edmd_relative_residual=residual_norm,
                   spectral_radius=float(np.max(np.abs(np.linalg.eigvals(koopman.matrix)))),
                   fit_seconds=fit_seconds)
    if residual is not None:
        metrics["residual_vs_mc"] = error_summary(residual, mc)
    with (output / "summary.json").open("w", encoding="utf-8") as stream:
        json.dump(dict(config=config, metrics=metrics), stream, indent=2, ensure_ascii=False)
    np.savez_compressed(output / "results.npz", times=times, mc=mc, pce=pce,
                        koopman_rollout=rollout, koopman_one_step=one_step,
                        residual_koopman=np.empty((0, 4)) if residual is None else residual,
                        pce_vs_mc_abs=np.abs(pce - mc),
                        rollout_vs_pce_abs=np.abs(rollout - pce),
                        rollout_vs_mc_abs=np.abs(rollout - mc),
                        one_step_vs_pce_abs=np.abs(one_step - pce[1:]),
                        residual_vs_mc_abs=np.empty((0, 4)) if residual is None else np.abs(residual - mc),
                        K=koopman.matrix, centers=koopman.centers,
                        config_json=json.dumps(config, ensure_ascii=False))
    make_plots(output, times, mc, pce, rollout, one_step, residual)
    print(f"EDMD residual {residual_norm:.6g}; fit {fit_seconds:.2f} s; results {output}", flush=True)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-trajectories", type=int, default=TRAIN_TRAJECTORIES)
    parser.add_argument("--train-steps", type=int, default=TRAIN_STEPS)
    parser.add_argument("--residual-results", type=Path)
    args = parser.parse_args()
    run(args.train_trajectories, args.train_steps, args.residual_results)
