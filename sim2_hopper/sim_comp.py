"""Fit a state-only bilinear model on direct hopper SDE transitions.

Run directly to examine 100 evenly spaced cached samples. --max-points changes
the diagnostic sample count. Both fits use the first 1000 trajectories and
their first 300 time steps from the existing caches (300000 transitions).
The comparison entry point requires existing PCE and SDE caches.
"""
from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from baselines.hopper_residual import (MeanLift, build_mean_model, local_jacobians, residual_statistics, load_or_generate_sde_data)
from pce_koopman_mpc.hopper_open_loop import (
    normalize_hopper_training_data,
)
from pce_koopman_mpc.hopper import Hopper


def training_subset_indices(source_path):
    """Same trajectory IDs for both caches, whose columns are time-major."""
    with np.load(source_path, allow_pickle=False) as cache:
        available_steps = int(cache["training_steps"])
        total_trajectories = int(cache["trajectories"])
    if available_steps < 300 or total_trajectories < 1000:
        raise ValueError("Training requires at least 1000 trajectories with 300 steps in the cache")
    steps = 300
    trajectory_ids = np.arange(1000)
    indices = (np.arange(steps)[:, None] * total_trajectories
               + trajectory_ids[None, :]).reshape(-1)
    return indices, trajectory_ids, steps


def controllability_spectrum(a, b):
    """Singular spectrum of [B, AB, ..., A**(n-1)B] in model coordinates."""
    blocks = [b]
    for _ in range(1, len(a)):
        blocks.append(a @ blocks[-1])
    matrix = np.hstack(blocks)
    if not np.all(np.isfinite(matrix)):
        raise FloatingPointError("Controllability powers overflowed; no rank assigned")
    return np.linalg.svd(matrix, compute_uv=False)


def save_transition_spectra(learned, inputs, times, output):
    """Inspect F_k at ten evenly spaced transition indices, including endpoints."""
    indices = np.unique(np.linspace(0, inputs.shape[1] - 1,
                                   min(10, inputs.shape[1]), dtype=int))
    matrices = np.stack([
        learned.A[:-1, :-1] + sum(h[:-1] * uj for h, uj in zip(learned.H, inputs[:, k]))
        for k in indices
    ])
    eigenvalues = np.stack([np.linalg.eigvals(f) for f in matrices])
    moduli = np.abs(eigenvalues)
    radius = moduli.max(axis=1)
    above = np.sum(moduli > 1.0, axis=1)
    # Report both the requested strict comparison and distance from unity.
    np.savez_compressed(output / "transition_spectra.npz", step_indices=indices,
                        time=times[indices], normalized_inputs=inputs[:, indices],
                        F=matrices, eigenvalues=eigenvalues, moduli=moduli,
                        spectral_radius=radius, count_above_one=above,
                        any_above_one=above > 0,
                        count_above_one_plus_1e_10=np.sum(moduli > 1 + 1e-10, axis=1))
    lines = ["F_k = A_qq + sum_j H_j,q u_j,k; 90 nonconstant lifted coordinates",
             "Uniformly spaced transition indices; input coordinates are normalized.",
             "step,time_s,spectral_radius,radius_minus_one,count_abs_gt_1,any_abs_gt_1,count_abs_gt_1_plus_1e-10"]
    for row, k in enumerate(indices):
        lines.append(f"{k},{times[k]:.8g},{radius[row]:.17g},{radius[row]-1:.17g},"
                     f"{above[row]},{bool(above[row])},{np.sum(moduli[row] > 1+1e-10)}")
    lines.append("Pointwise spectra do not determine stability of time-varying matrix products.")
    report = "\n".join(lines)
    (output / "transition_spectra.txt").write_text(report, encoding="utf-8")
    rows = np.array([(k, times[k], j, value.real, value.imag, abs(value), abs(value) > 1)
                     for row, k in enumerate(indices)
                     for j, value in enumerate(eigenvalues[row])])
    np.savetxt(output / "transition_eigenvalues.csv", rows, delimiter=",",
               header="step,time_s,eigenvalue_index,real,imag,modulus,abs_gt_1", comments="")
    print(report, flush=True)


def comparison_references(source_path, plant, physical_inputs, samples, seed, output):
    from pce_koopman_mpc.monte_carlo import Monte_Carlo_sim
    from pce_koopman_mpc.hopper_open_loop import build_hopper_koopman_model, initial_statistics_state
    from pce_koopman_mpc.prediction import rollout_koopman_prediction

    with np.load(source_path, allow_pickle=False) as cache:
        pce_model = build_hopper_koopman_model(random_seed=int(cache["random_seed"]))
        selected, trajectory_ids, training_steps = training_subset_indices(source_path)
        data = tuple(np.array(cache[key][:, selected], dtype=float, copy=True)
                     for key in ("current", "following", "inputs"))
    print(f"PCE-Koopman training: {len(trajectory_ids)} trajectories x {training_steps} steps = {len(selected)} samples", flush=True)
    pce_fit = pce_model.fit_bilinear(*normalize_hopper_training_data(pce_model, *data))
    predicted = rollout_koopman_prediction(
        pce_model, pce_fit, initial_statistics_state(plant), physical_inputs)
    pce_mean = predicted[:9].T
    pce_std = np.zeros_like(pce_mean)
    pce_std[:, :6] = predicted[9:15].T
    pce_std[:, 7:9] = predicted[15:17].T
    reference_mc = Monte_Carlo_sim(samples, plant.state_size)
    reference_mc.MC_initial(plant.initial_state)
    plant.reset_rng(seed)
    for control in physical_inputs.T:
        reference_mc.MC_dynamic(control, plant.dynamics)
    true_mean, _, true_std = reference_mc.MC_ave()
    np.savez_compressed(output / "pce_koopman_model.npz", A=pce_fit.A, B=pce_fit.B,
                        H=np.stack(pce_fit.H), C=pce_fit.C,
                        training_indices=selected, trajectory_ids=trajectory_ids,
                        training_steps=training_steps,
                        relative_residual=pce_fit.relative_residual)
    return true_mean.T, true_std.T, pce_mean, pce_std, np.asarray(reference_mc.history)


def simulate_residual_noise(model, learned, mean, cov, constant_max, output,
                            samples=1000, duration=10.0, seed=42, source_path=None):
    import matplotlib.pyplot as plt

    if source_path is None:
        source_path = Path(__file__).with_name("training_dataset.npz")
    with np.load(source_path, allow_pickle=False) as cache:
        noise = {key: float(cache[key]) for key in
                 ("thrust_noise_std", "pitch_noise_std", "yaw_noise_std")}
    plant = Hopper(final_time=duration, **noise)
    steps = plant.n_steps
    q_cov = cov[:-1, :-1]
    if not np.allclose(q_cov, q_cov.T, rtol=1e-12, atol=0):
        raise ValueError("Residual covariance is not symmetric")
    values, vectors = np.linalg.eigh((q_cov + q_cov.T) / 2)
    tolerance = 100 * len(values) * np.finfo(float).eps * np.max(np.abs(values))
    if values.min() < -tolerance:
        raise ValueError("Residual covariance has significantly negative eigenvalues")
    factor = vectors * np.sqrt(np.maximum(values, 0))[None, :]
    np.savez_compressed(output / "residual_covariance.npz", residual_mean=mean,
                        Cov=cov, Q=q_cov, factor=factor, eigenvalues=values,
                        psd_tolerance=tolerance, constant_residual_max=constant_max,
                        constant_row_error=learned.A[-1] - np.eye(model.n_lift)[-1],
                        constant_B=learned.B[-1], constant_H=np.stack(learned.H)[:, -1])
    times = np.arange(steps + 1) * plant.sample_time
    physical_inputs = np.column_stack([plant.control_input(t) for t in times[:-1]])
    inputs = model.normalize_input(physical_inputs)
    save_transition_spectra(learned, inputs, times, output)
    initial = model.lift(model.normalize_state(plant.initial_state))[:, 0]
    z = np.repeat(initial[:, None], samples, axis=1)
    nominal = initial.copy()
    rng = np.random.default_rng(seed)
    trajectories = np.full((steps + 1, 9, samples), np.nan)
    nominal_states = np.full((steps + 1, 9), np.nan)
    analytic_cov = np.full((steps + 1, 9, 9), np.nan)
    # Derivative of the existing affine inverse normalization, including passthroughs.
    scale = model.denormalize_state(np.ones(9)) - model.denormalize_state(np.zeros(9))
    decode = scale[:, None] * learned.C[:, :-1]
    p = np.zeros((90, 90))
    status = "completed"
    failure_step = -1
    failed_trajectories = np.array([], dtype=int)
    last = 0
    for k in range(steps + 1):
        trajectories[k] = model.denormalize_state(learned.C @ z)
        nominal_states[k] = model.denormalize_state(learned.C @ nominal)
        analytic_cov[k] = decode @ p @ decode.T
        last = k
        invalid = ~np.isfinite(trajectories[k]).all(axis=0) | ~np.isfinite(z).all(axis=0)
        if invalid.any() or not np.isfinite(analytic_cov[k]).all() or not np.isfinite(nominal_states[k]).all():
            status = "nonfinite propagation"
            failure_step = k
            failed_trajectories = np.flatnonzero(invalid)
            break
        if k == steps:
            break
        f = learned.A[:-1, :-1] + sum(h[:-1] * uj for h, uj in zip(learned.H, inputs[:, k]))
        offset = learned.A[:-1, -1] + learned.B[:-1] @ inputs[:, k]
        with np.errstate(over="ignore", invalid="ignore"):
            z[:-1] = f @ z[:-1] + offset[:, None] + factor @ rng.standard_normal((90, samples))
            z[-1] = 1.0
            nominal[:-1] = f @ nominal[:-1] + offset
            nominal[-1] = 1.0
            p = f @ p @ f.T + q_cov
        if (k + 1) % 50 == 0:
            print(f"Monte Carlo: {k + 1}/{steps} steps, {samples} trajectories", flush=True)
    trajectories = trajectories[:last + 1]
    with np.errstate(over="ignore", invalid="ignore"):
        mc_mean = trajectories.mean(axis=2)
        centered = trajectories - mc_mean[:, :, None]
        mc_cov = np.einsum("tir,tjr->tij", centered, centered) / (samples - 1)
        mc_std = np.sqrt(np.diagonal(mc_cov, axis1=1, axis2=2))
    np.savez_compressed(output / "monte_carlo.npz", time=times[:last+1],
                        trajectories=trajectories, mean=mc_mean, std=mc_std,
                        covariance=mc_cov, analytic_covariance=analytic_cov[:last+1],
                        nominal=nominal_states[:last+1], inputs=physical_inputs,
                        initial_state=plant.initial_state, seed=seed, samples=samples,
                        status=status, failure_step=failure_step,
                        failed_trajectories=failed_trajectories, constant_fixed=True)
    true_mean, true_std, pce_mean, pce_std, true_trajectories = comparison_references(
        source_path, plant, physical_inputs, samples, seed, output)
    np.savez_compressed(output / "three_way_comparison.npz", time=times,
                        inputs=physical_inputs, initial_state=plant.initial_state,
                        samples=samples, seed=seed, source_dataset=str(source_path.resolve()),
                        true_mean=true_mean, true_std=true_std,
                        pce_koopman_mean=pce_mean, pce_koopman_std=pce_std,
                        bilinear_mc_mean=mc_mean, bilinear_mc_std=mc_std,
                        bilinear_mc_time=times[:last+1], bilinear_mc_status=status,
                        true_trajectories=true_trajectories)
    from scipy.io import savemat
    savemat(output / "hopper_std_comparison.mat", {
        "time": times, "true_std": true_std,
        "pce_koopman_std": pce_std,
        "bilinear_mc_std": mc_std,
        "bilinear_mc_time": times[:last+1],
    })
    units = ["m"] * 3 + ["m/s"] * 3 + ["kg", "rad", "rad"]
    for kind in ("mean", "std"):
        fig, axes = plt.subplots(3, 3, figsize=(13, 10), constrained_layout=True)
        for j, ax in enumerate(axes.flat):
            if kind == "std" and j == 6:
                ax.set_visible(False)
                continue
            ax.plot(times, (true_mean if kind == "mean" else true_std)[:, j],
                    color="black", label="True system MC")
            ax.plot(times, (pce_mean if kind == "mean" else pce_std)[:, j],
                    "--", color="tab:blue", label="PCE-Koopman")
            ax.plot(times[:last+1], (mc_mean if kind == "mean" else mc_std)[:, j],
                    "-.", color="tab:orange", label="Bilinear Koopman MC")
            ax.set(title=plant.state_names[j], xlabel="Time [s]",
                   ylabel=units[j])
            ax.grid(True)
        axes.flat[0].legend()
        fig.savefig(output / f"monte_carlo_{kind}.png", dpi=160)
        plt.close(fig)
    summary = [f"Monte Carlo status: {status}; samples={samples}; last time={times[last]:g} s",
               f"Constant-row max training residual: {constant_max:.6g}"]
    summary += [f"Final std {name}: {value:.6g} {unit}" for name, value, unit in zip(plant.state_names, mc_std[-1], units)]
    (output / "monte_carlo_summary.txt").write_text("\n".join(summary), encoding="utf-8")
    print("\n".join(summary))
    write_std_nrmse(output, plant.state_names, true_std, pce_std, mc_std)


def write_std_nrmse(output, state_names, true_std, pce_std, mc_std):
    """Compare eight standard-deviation curves on their common time horizon."""
    state_indices = (0, 1, 2, 3, 4, 5, 7, 8)
    n_times = len(mc_std)
    if n_times < 2 or len(true_std) < n_times or len(pce_std) < n_times:
        raise ValueError("Standard-deviation curves need at least two common time points")
    reference = np.asarray(true_std[:n_times, state_indices], dtype=float)
    estimates = (np.asarray(pce_std[:n_times, state_indices], dtype=float),
                 np.asarray(mc_std[:, state_indices], dtype=float))
    if not all(np.isfinite(curve).all() for curve in (reference, *estimates)):
        raise ValueError("Standard-deviation curves contain nonfinite values")
    reference_range = np.ptp(reference, axis=0)
    if np.any(reference_range == 0):
        names = [state_names[state_indices[i]] for i in np.flatnonzero(reference_range == 0)]
        raise ValueError(f"True system MC standard-deviation range is zero for {names}")
    scores = [np.sqrt(np.mean((estimate - reference) ** 2, axis=0)) / reference_range
              for estimate in estimates]
    lines = [f"Standard deviation NRMSE over {n_times} common time points",
             "NRMSE = RMSE / (max(true system MC std) - min(true system MC std))",
             f"{'State':<8} {'MC std range':>14} {'PCE-Koopman':>16} {'Bilinear Koopman MC':>21}"]
    for i, state_index in enumerate(state_indices):
        lines.append(f"{state_names[state_index]:<8} {reference_range[i]:14.6g} "
                     f"{scores[0][i]:16.6g} {scores[1][i]:21.6g}")
    report = "\n".join(lines) + "\n"
    (output / "std_nrmse.txt").write_text(report, encoding="utf-8")
    print(report, end="")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dataset", type=Path,
                        default=Path(__file__).with_name("training_dataset.npz"))
    parser.add_argument("--dataset", type=Path,
                        default=Path(__file__).with_name("training_dataset_sde.npz"))
    parser.add_argument("--max-points", type=int, default=100)
    parser.add_argument("--samples", type=int, default=1000)
    parser.add_argument("--simulation-time", type=float, default=10.0)
    parser.add_argument("--mc-seed", type=int, default=42)
    parser.add_argument("--seed", type=int, default=None,
                        help="RBF seed; default is the cache random_seed")
    args = parser.parse_args()
    if args.samples < 2:
        parser.error("--samples must be at least 2")
    if args.max_points is not None and args.max_points < 1:
        parser.error("--max-points must be positive")
    if not args.source_dataset.is_file() or not args.dataset.is_file():
        parser.error("Both existing training caches are required; no dataset generation in this experiment")
    current, following, inputs, data_seed = load_or_generate_sde_data(
        args.source_dataset, args.dataset)
    seed = args.seed if args.seed is not None else data_seed
    count = current.shape[1]
    if (current.shape != (9, count) or following.shape != current.shape
            or inputs.shape != (3, count) or count == 0):
        raise ValueError("Invalid cached transition shapes")
    if not all(np.isfinite(x).all() for x in (current, following, inputs)):
        raise ValueError("Nonfinite cached transitions")
    selected, trajectory_ids, training_steps = training_subset_indices(args.source_dataset)
    current, following, inputs = (array[:, selected].copy()
                                  for array in (current, following, inputs))
    count = current.shape[1]
    print(f"State-only Koopman training: {len(trajectory_ids)} trajectories x {training_steps} steps = {count} samples", flush=True)
    model = build_mean_model(seed)
    x, y, u = normalize_hopper_training_data(model, current, following, inputs)
    learned = model.fit_bilinear(x, y, u)
    indices = (np.arange(count) if args.max_points is None else
               np.unique(np.linspace(0, count - 1, min(count, args.max_points), dtype=int)))
    output = ROOT / "results/02_hopper_open_loop" / ("run_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    output.mkdir(parents=True)
    np.savez_compressed(output / "model.npz", A=learned.A, B=learned.B,
                        H=np.stack(learned.H), C=learned.C, seed=seed,
                        relative_residual=learned.relative_residual,
                        training_indices=selected, trajectory_ids=trajectory_ids,
                        training_steps=training_steps,
                        dataset=str(args.dataset.resolve()))
    # Save spectra progressively, so a long all-sample run retains diagnostics.
    full = np.lib.format.open_memmap(output / "full_singular_values.npy",
                                    mode="w+", dtype=float, shape=(len(indices), 91))
    dynamic = np.lib.format.open_memmap(output / "dynamic_singular_values.npy",
                                       mode="w+", dtype=float, shape=(len(indices), 90))
    full[:] = np.nan
    dynamic[:] = np.nan
    np.savez_compressed(output / "points.npz", indices=indices,
                        source_indices=selected[indices],
                        states=current[:, indices], inputs=inputs[:, indices])
    for row, index in enumerate(indices):
        z = model.lift(x[:, index:index + 1])[:, 0]
        a, b = local_jacobians(learned, z, u[:, index])
        full[row] = controllability_spectrum(a, b)
        dynamic[row] = controllability_spectrum(a[:-1, :-1], b[:-1])
        if (row + 1) % 100 == 0 or row + 1 == len(indices):
            full.flush()
            dynamic.flush()
            print(f"Linearizations: {row + 1}/{len(indices)}", flush=True)
    lines = [f"Training samples: {count}; diagnostic points: {len(indices)}",
             f"Both models use trajectory IDs 0..{trajectory_ids[-1]}, all {training_steps} steps; cache data unchanged.",
             f"Data: direct hopper SDE state transitions (not PCE means)",
             f"Lift: 91 = 9 physical states + 80 RBF + 1/m + constant",
             f"Training relative residual: {learned.relative_residual:.8g}"]
    for name, spectrum, n in (("full", full, 91), ("dynamic", dynamic, 90)):
        for rtol in (3 * n * np.finfo(float).eps, 1e-12, 1e-10, 1e-8):
            ranks = np.sum(spectrum > rtol * spectrum[:, :1], axis=1)
            lines.append(f"{name}: rtol={rtol:.4g}, ranks={ranks.min()}..{ranks.max()}/{n}, full-rank={np.sum(ranks == n)}/{len(indices)}")
    lines += [
        "Ranks use raw Kalman-matrix singular values in the existing normalized coordinates.",
        "Powers and scaling can make numerical ranks ill-conditioned; inspect tolerance sensitivity.",
        "The constant observable is fixed at 1; its perturbation is zero. Dynamic ranks omit it.",
        "An operating-point Jacobian need not be an equilibrium linearization.",
        "Rank deficiency of these linearizations does not prove nonlinear bilinear uncontrollability.",
        "Training residual alone does not establish open-loop prediction accuracy; use held-out trajectories.",
    ]
    report = "\n".join(lines)
    (output / "summary.txt").write_text(report, encoding="utf-8")
    print(report)
    print(f"Results: {output}")
    mean, cov, constant_max = residual_statistics(model, learned, x, y, u)
    simulate_residual_noise(model, learned, mean, cov, constant_max, output,
                            args.samples, args.simulation_time, args.mc_seed,
                            args.source_dataset)


if __name__ == "__main__":
    main()
