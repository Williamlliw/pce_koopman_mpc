"""Compare four marginal statistics with the second-order mixed moment q11."""
from __future__ import annotations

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
from sim1_vdp.run_pce_koopman import (
    DT, INITIAL_RANGE, MC_TRAJECTORIES, MU, N_RBF, NOISE_STD, SEED,
    TEST_INITIAL, TEST_STEPS, X1_VARIANCE_RANGE, X2_VARIANCE_RANGE,
    X1_STD_RANGE, X2_STD_RANGE,
    load_or_generate_training,
)
from pce_koopman_mpc.vdp.statistical_koopman import (JointCoordinates, StatisticalKoopman, VarianceCoordinates,
    StandardDeviationCoordinates, variances_to_standard_deviations)
from baselines.vdp_residual import train_and_propagate_residual


MIXED_POWERS = ((1, 1),)
MIXED_NAMES = ("q11",)
PCE_TRAIN_TRAJECTORIES = 1000
RESIDUAL_TRAIN_TRAJECTORIES = 1000
TRAIN_STEPS = 60  # 3 s at DT = 0.05 s for both models


def load_or_generate_mixed(root: Path, initials: np.ndarray,
                           marginal: np.ndarray, steps: int) -> tuple[np.ndarray, Path]:
    count = len(initials)
    path = root / f"training_pce_covariance_p2_{count}x{steps}.npz"
    config = dict(system_id="vanderpol_additive_process_noise_hermite_p2_covariance_v1",
                  mu=MU, noise_std=NOISE_STD, dt=DT, seed=SEED,
                  count=count, steps=steps, initial_range=INITIAL_RANGE,
                  powers=MIXED_POWERS)
    if path.exists():
        with np.load(path, allow_pickle=False) as saved:
            if (json.loads(str(saved["config_json"])) != json.loads(json.dumps(config))
                    or not np.array_equal(saved["initials"], initials)
                    or saved["mixed"].shape != (count, steps + 1, 1)):
                raise ValueError(f"incompatible mixed-moment cache: {path}")
            mixed = saved["mixed"]
        print(f"Reused mixed-moment cache: {path}", flush=True)
        return mixed, path

    # The earlier ten-state run computed q11 on these identical PCE paths.
    legacy = root / f"training_pce_mixed_p2_{count}x{steps}.npz"
    if legacy.exists():
        with np.load(legacy, allow_pickle=False) as saved:
            old_config = json.loads(str(saved["config_json"]))
            if (old_config.get("mu") == MU and old_config.get("noise_std") == NOISE_STD
                    and old_config.get("dt") == DT and old_config.get("seed") == SEED
                    and old_config.get("count") == count and old_config.get("steps") == steps
                    and tuple(map(tuple, old_config.get("powers", ())))[0] == (1, 1)
                    and np.array_equal(saved["initials"], initials)
                    and saved["mixed"].shape == (count, steps + 1, 6)):
                mixed = saved["mixed"][..., :1]
                np.savez_compressed(path, mixed=mixed, initials=initials,
                                    times=np.arange(steps + 1) * DT,
                                    config_json=json.dumps(config, ensure_ascii=False))
                print(f"Extracted q11 from matching prior cache: {path}", flush=True)
                return mixed, path

    mixed = np.empty((count, steps + 1, 1))
    model = QuadraticVanDerPolPCE(MU, NOISE_STD, DT)
    started = perf_counter()
    for start in range(0, count, 500):
        stop = min(start + 500, count)
        five = model.simulate_with_covariance(initials[start:stop], steps)
        if not np.array_equal(five[..., :4], marginal[start:stop]):
            raise AssertionError("mixed reconstruction changed marginal PCE statistics")
        mixed[start:stop] = five[..., 4:]
        if stop % 1000 == 0 or stop == count:
            print(f"Covariance q11: {stop}/{count}", flush=True)
    if not np.isfinite(mixed).all():
        raise FloatingPointError("nonfinite mixed moments")
    np.savez_compressed(path, mixed=mixed, initials=initials,
                        times=np.arange(steps + 1) * DT,
                        config_json=json.dumps(config, ensure_ascii=False))
    print(f"Generated mixed-moment cache in {perf_counter()-started:.2f} s: {path}", flush=True)
    return mixed, path


def mean_absolute_error(estimate: np.ndarray, reference: np.ndarray) -> list[float]:
    return np.mean(np.abs(estimate - reference), axis=0).tolist()


def normalized_four_error(estimate: np.ndarray, reference: np.ndarray) -> float:
    scale = np.maximum(np.sqrt(np.mean(reference**2, axis=0)), 1e-12)
    return float(np.mean(np.mean(np.abs(estimate - reference), axis=0) / scale))


def make_plots(output: Path, times: np.ndarray, mc: np.ndarray, pce: np.ndarray,
               joint: np.ndarray, residual: np.ndarray) -> None:
    names = ("x1 mean", "x1 std", "x2 mean", "x2 std")
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), sharex=True)
    for j, ax in enumerate(axes.flat):
        ax.plot(times, mc[:, j], label="SDE MC", linewidth=2)
        ax.plot(times, pce[:, j], label="PCE", linewidth=2)
        ax.plot(times, joint[:, j], ":", label="5-stat Koopman", linewidth=2)
        ax.plot(times, residual[:, j], "-.", label="Residual Koopman MC")
        ax.set_title(names[j])
        ax.grid(True, alpha=0.3)
    for ax in axes[-1]:
        ax.set_xlabel("Time (s)")
    axes[0, 0].legend()
    fig.tight_layout()
    fig.savefig(output / "marginal_comparison.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(times, pce[:, 4], label="PCE q11")
    ax.plot(times, joint[:, 4], "--", label="5-stat Koopman q11")
    ax.set_xlabel("Time (s)")
    ax.set_title("Centered covariance q11")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output / "covariance_q11.png", dpi=180)
    plt.close(fig)


def run() -> Path:
    root = Path(__file__).resolve().parent
    initials, marginal_train, source_cache = load_or_generate_training(
        root, PCE_TRAIN_TRAJECTORIES, TRAIN_STEPS)
    mixed_train, mixed_cache = load_or_generate_mixed(
        root, initials, marginal_train, TRAIN_STEPS)
    training = variances_to_standard_deviations(
        np.concatenate((marginal_train, mixed_train), axis=-1))
    marginal_coordinates = VarianceCoordinates(X1_VARIANCE_RANGE, X2_VARIANCE_RANGE)
    scale = np.max(np.abs(mixed_train), axis=(0, 1))
    coordinates = JointCoordinates(StandardDeviationCoordinates(X1_STD_RANGE, X2_STD_RANGE), scale)
    current = coordinates.normalize(training[:, :-1].reshape(-1, 5)).T
    following = coordinates.normalize(training[:, 1:].reshape(-1, 5)).T

    model = StatisticalKoopman(N_RBF, SEED, state_dimension=5)
    started = perf_counter()
    residual = model.fit_batched(current, following)
    fit_seconds = perf_counter() - started
    test_variance = QuadraticVanDerPolPCE(MU, NOISE_STD, DT).simulate_with_covariance(
        np.array([TEST_INITIAL]), TEST_STEPS)[0]
    test = variances_to_standard_deviations(test_variance)
    prediction = coordinates.denormalize(
        model.rollout(coordinates.normalize(test[0]), TEST_STEPS))
    one_step = coordinates.denormalize(model.one_step(
        coordinates.normalize(test[:-1]).T).T)

    marginal_current = marginal_coordinates.normalize(
        marginal_train[:, :-1].reshape(-1, 4)).T
    marginal_following = marginal_coordinates.normalize(
        marginal_train[:, 1:].reshape(-1, 4)).T
    marginal_model = StatisticalKoopman(N_RBF, SEED, state_dimension=4)
    marginal_residual = marginal_model.fit_batched(marginal_current, marginal_following)
    marginal_rollout = marginal_coordinates.denormalize(
        marginal_model.rollout(marginal_coordinates.normalize(test_variance[0, :4]), TEST_STEPS))
    marginal_one_step = marginal_coordinates.denormalize(
        marginal_model.one_step(marginal_coordinates.normalize(test_variance[:-1, :4]).T).T)
    times = np.arange(TEST_STEPS + 1) * DT
    mc, residual_mc, residual_details, residual_model_data = train_and_propagate_residual(
        initials, RESIDUAL_TRAIN_TRAJECTORIES=RESIDUAL_TRAIN_TRAJECTORIES,
        TRAIN_STEPS=TRAIN_STEPS, N_RBF=N_RBF, INITIAL_RANGE=INITIAL_RANGE,
        TEST_INITIAL=TEST_INITIAL, MC_TRAJECTORIES=MC_TRAJECTORIES,
        TEST_STEPS=TEST_STEPS, MU=MU, NOISE_STD=NOISE_STD, DT=DT, SEED=SEED)
    mc = variances_to_standard_deviations(mc)
    residual_mc = variances_to_standard_deviations(residual_mc)

    early = 31  # 0 through 1.5 seconds, inclusive
    metrics = dict(
        marginal_rollout_mae=mean_absolute_error(marginal_rollout, test_variance[:, :4]),
        joint_rollout_mae=mean_absolute_error(prediction[:, :4], test[:, :4]),
        marginal_one_step_mae=mean_absolute_error(marginal_one_step, test_variance[1:, :4]),
        joint_one_step_mae=mean_absolute_error(one_step[:, :4], test[1:, :4]),
        joint_mixed_rollout_mae=mean_absolute_error(prediction[:, 4:], test[:, 4:]),
        marginal_variance_normalized_error_3s=normalized_four_error(
            marginal_rollout, test_variance[:, :4]),
        joint_std_normalized_error_3s=normalized_four_error(
            prediction[:, :4], test[:, :4]),
        marginal_variance_normalized_error_1p5s=normalized_four_error(
            marginal_rollout[:early], test_variance[:early, :4]),
        joint_std_normalized_error_1p5s=normalized_four_error(
            prediction[:early, :4], test[:early, :4]),
        marginal_negative_variance=np.sum(marginal_rollout[:, [1, 3]] < 0, axis=0).tolist(),
        joint_negative_std=np.sum(prediction[:, [1, 3]] < 0, axis=0).tolist(),
        training_std_inside_normalized_range=np.mean(
            np.abs(coordinates.normalize(training)[..., [1, 3]]) <= 1.0,
            axis=(0, 1)).tolist(),
        residual_vs_mc_mae=mean_absolute_error(residual_mc, mc),
        residual_edmd_relative_residual=residual_details["edmd_relative_residual"],
        edmd_relative_residual=residual,
        marginal_edmd_relative_residual=marginal_residual,
        spectral_radius=float(np.max(np.abs(np.linalg.eigvals(model.matrix)))),
        fit_seconds=fit_seconds,
    )
    output = ROOT / "results/01_vdp" / ("run_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
    output.mkdir(parents=True)
    config = dict(train_trajectories=PCE_TRAIN_TRAJECTORIES, train_steps=TRAIN_STEPS,
                  test_steps=TEST_STEPS, n_rbf=N_RBF,
                  mixed_names=MIXED_NAMES, mixed_scale=scale.tolist(),
                  x1_variance_range=X1_VARIANCE_RANGE,
                  x2_variance_range=X2_VARIANCE_RANGE,
                  x1_std_range=X1_STD_RANGE, x2_std_range=X2_STD_RANGE,
                  joint_statistics=("x1_mean", "x1_std", "x2_mean", "x2_std", "q11"),
                  marginal_statistics=("x1_mean", "x1_variance", "x2_mean", "x2_variance"),
                  center_generation="seeded_uniform_for_state_dimension_and_rbf_count",
                  source_cache=str(source_cache), mixed_cache=str(mixed_cache),
                  baseline="refitted from the same four-statistic training cache",
                  residual_training=residual_details,
                  residual_training_initials="same nominal initials as PCE training cache",
                  mc_trajectories=MC_TRAJECTORIES, seed=SEED,
                  test_initial=TEST_INITIAL)
    (output / "summary.json").write_text(
        json.dumps(dict(config=config, metrics=metrics), ensure_ascii=False, indent=2),
        encoding="utf-8")
    np.savez_compressed(output / "results.npz", times=times, mc=mc,
                        residual_koopman_mc=residual_mc,
                        pce=test, pce_variance=test_variance,
                        marginal_rollout=marginal_rollout,
                        joint_rollout=prediction, marginal_one_step=marginal_one_step,
                        joint_one_step=one_step, K=model.matrix, centers=model.centers,
                        marginal_K=marginal_model.matrix, marginal_centers=marginal_model.centers,
                        residual_A=residual_model_data["A"],
                        residual_centers=residual_model_data["centers"],
                        residual_mean=residual_model_data["residual_mean"],
                        residual_covariance=residual_model_data["residual_covariance"],
                        mixed_scale=scale)
    make_plots(output, times, mc, test, prediction, residual_mc)
    from scipy.io import savemat
    savemat(output / "marginal_comparison.mat", {
        "time": times, "sde_mc": mc[:, :4], "pce": test[:, :4],
        "pce_koopman": prediction[:, :4],
        "residual_koopman_mc": residual_mc[:, :4],
    })
    print(f"5-stat EDMD residual {residual:.6g}; fit {fit_seconds:.2f} s; results {output}",
          flush=True)
    return output


if __name__ == "__main__":
    run()
