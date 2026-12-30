"""Van der Pol Koopman residual-noise propagation experiment.

Run with the project's mpc_20250501 Python environment.  State coordinates
are used directly throughout (there is no model/physical coordinate map).
"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pce_koopman_mpc.vdp.dynamics import drift, simulate
from pce_koopman_mpc.koopman import KoopmanModel


# Explicit experiment parameters.
MU = 1.0
NOISE_STD = 0.1          # additive acceleration Wiener intensity
DT = 0.05
TRAIN_TRAJECTORIES = 1000
TRAIN_STEPS = 100
SIMULATION_TIME = 3.0
STEPS = round(SIMULATION_TIME / DT)
MC_TRAJECTORIES = 1000
INITIAL_LOW, INITIAL_HIGH = -1.0, 1.0
SEED = 42
N_RBF = 48  # 2 states + 48 RBF = 50 lifted coordinates


def main() -> None:
    rng = np.random.default_rng(SEED)
    initial = rng.uniform(INITIAL_LOW, INITIAL_HIGH, (2, TRAIN_TRAJECTORIES))
    training = simulate(initial, TRAIN_STEPS, rng)
    current = training[:-1].transpose(1, 0, 2).reshape(2, -1)
    following = training[1:].transpose(1, 0, 2).reshape(2, -1)
    inputs = np.zeros((1, current.shape[1]))

    # Identity state coordinates; default Koopman RBF lift.
    model = KoopmanModel(nx=2, ny=2, nu=1, n_rbf=N_RBF,
                         rbf_type="thinplate", state_range=(INITIAL_LOW, INITIAL_HIGH),
                         input_range=(-1.0, 1.0), random_seed=SEED)
    learned = model.fit(current, following, inputs)
    spectral_radius = float(np.max(np.abs(np.linalg.eigvals(learned.A))))
    print(f"Spectral radius of A: {spectral_radius:.12g}")
    # The state is included as the leading coordinates of the default lift.
    # For this experiment the requested output map is the 2-by-2 identity.
    output_map = np.eye(2)
    z_current, z_next = model.lift(current), model.lift(following)
    residual = z_next - learned.A @ z_current
    residual_mean = residual.mean(axis=1)
    residual_cov = np.cov(residual)
    # Default lift contains states and RBFs only; all coordinates are dynamic.
    q = (residual_cov + residual_cov.T) / 2
    eigval, eigvec = np.linalg.eigh(q)
    tol = 100 * len(eigval) * np.finfo(float).eps * max(1.0, np.max(np.abs(eigval)))
    if eigval.min() < -tol:
        raise ValueError("Residual covariance is not positive semidefinite")
    factor = eigvec * np.sqrt(np.maximum(eigval, 0.0))[None, :]

    mc_initial = np.repeat(np.array([[0.5], [-0.5]]), MC_TRAJECTORIES, axis=1)
    truth = simulate(mc_initial, STEPS, rng)
    z = model.lift(mc_initial)
    estimate = np.empty((STEPS + 1, 2, MC_TRAJECTORIES))
    for k in range(STEPS + 1):
        estimate[k] = output_map @ z[:2]
        if k < STEPS:
            z = learned.A @ z
            z += residual_mean[:, None] + factor @ rng.standard_normal((model.n_lift, MC_TRAJECTORIES))

    out = ROOT / "results/01_vdp" / ("results_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
    out.mkdir(parents=True)
    times = np.arange(STEPS + 1) * DT
    np.savez_compressed(out / "results.npz", time=times, truth=truth, koopman=estimate,
                         truth_mean=truth.mean(axis=2), truth_variance=truth.var(axis=2),
                         koopman_mean=estimate.mean(axis=2), koopman_variance=estimate.var(axis=2),
                         A=learned.A, B=learned.B, C=output_map, residual_mean=residual_mean,
                         residual_covariance=residual_cov, relative_residual=learned.relative_residual,
                         mu=MU, noise_std=NOISE_STD, dt=DT, seed=SEED,
                         training_trajectories=TRAIN_TRAJECTORIES, training_steps=TRAIN_STEPS,
                         n_lift=model.n_lift, centers=model.centers,
                         mc_trajectories=MC_TRAJECTORIES)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
    for state in range(2):
        axes[state, 0].plot(times, truth.mean(axis=2)[:, state], label="Van der Pol MC")
        axes[state, 0].plot(times, estimate.mean(axis=2)[:, state], label="Koopman residual MC")
        axes[state, 0].set_ylabel(f"x{state + 1} mean")
        axes[state, 0].legend()
        axes[state, 1].plot(times, truth.var(axis=2)[:, state], label="Van der Pol MC")
        axes[state, 1].plot(times, estimate.var(axis=2)[:, state], label="Koopman residual MC")
        axes[state, 1].set_ylabel(f"x{state + 1} variance")
        axes[state, 1].legend()
    for ax in axes[-1]:
        ax.set_xlabel("Time (s)")
    fig.tight_layout()
    fig.savefig(out / "mean_variance.png", dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    for state, ax in enumerate(axes):
        ax.plot(times, truth.mean(axis=2)[:, state], label="Van der Pol MC", linewidth=2)
        ax.plot(times, estimate.mean(axis=2)[:, state], "--", label="Koopman residual MC", linewidth=2)
        ax.set_ylabel(f"x{state + 1} mean")
        ax.grid(True, alpha=0.3)
        ax.legend()
    axes[-1].set_xlabel("Time (s)")
    fig.tight_layout()
    fig.savefig(out / "mean_comparison.png", dpi=180)
    plt.close(fig)
    print("Final truth / Koopman means:", truth[-1].mean(axis=1), estimate[-1].mean(axis=1))
    print("Final truth / Koopman variances:", truth[-1].var(axis=1), estimate[-1].var(axis=1))
    print(f"EDMD residual: {learned.relative_residual:.6g}; results: {out}")


if __name__ == "__main__":
    main()
