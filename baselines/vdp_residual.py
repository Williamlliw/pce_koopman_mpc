"""Residual-noise Koopman baseline for matched Van der Pol paths."""
from __future__ import annotations
from time import perf_counter
import numpy as np
from pce_koopman_mpc.koopman import KoopmanModel
from pce_koopman_mpc.vdp import dynamics as residual_system

def train_and_propagate_residual(
    initials: np.ndarray,
    *,
    RESIDUAL_TRAIN_TRAJECTORIES: int,
    TRAIN_STEPS: int,
    N_RBF: int,
    INITIAL_RANGE: tuple,
    TEST_INITIAL: tuple,
    MC_TRAJECTORIES: int,
    TEST_STEPS: int,
    MU: float,
    NOISE_STD: float,
    DT: float,
    SEED: int,
) -> tuple[np.ndarray, np.ndarray, dict, dict]:
    """Fit the original-state residual Koopman on 1000 matched 3 s SDE paths."""
    if initials.shape != (RESIDUAL_TRAIN_TRAJECTORIES, 2):
        raise ValueError("residual training initials have incorrect shape")
    if ((residual_system.MU, residual_system.NOISE_STD, residual_system.DT,
         residual_system.SEED, residual_system.INITIAL_LOW,
         residual_system.INITIAL_HIGH)
            != (MU, NOISE_STD, DT, SEED, *INITIAL_RANGE)):
        raise ValueError("residual SDE parameters differ from the PCE experiment")

    training_rng = np.random.default_rng(SEED)
    training = residual_system.simulate(initials.T, TRAIN_STEPS, training_rng)
    current = training[:-1].transpose(1, 0, 2).reshape(2, -1)
    following = training[1:].transpose(1, 0, 2).reshape(2, -1)
    residual_model = KoopmanModel(nx=2, ny=2, nu=1,
                                  n_rbf=N_RBF, rbf_type="thinplate",
                                  state_range=INITIAL_RANGE, input_range=(-1.0, 1.0),
                                  random_seed=SEED)
    started = perf_counter()
    learned = residual_model.fit(current, following, np.zeros((1, current.shape[1])))
    lifted_residual = residual_model.lift(following) - learned.A @ residual_model.lift(current)
    residual_mean = lifted_residual.mean(axis=1)
    residual_covariance = np.cov(lifted_residual)
    covariance = (residual_covariance + residual_covariance.T) / 2.0
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    tolerance = 100 * len(eigenvalues) * np.finfo(float).eps * max(1.0, np.max(np.abs(eigenvalues)))
    if eigenvalues.min() < -tolerance:
        raise ValueError("residual covariance is not positive semidefinite")
    noise_factor = eigenvectors * np.sqrt(np.maximum(eigenvalues, 0.0))[None, :]
    fit_seconds = perf_counter() - started

    test_initial = np.repeat(np.asarray(TEST_INITIAL, dtype=float)[:, None],
                             MC_TRAJECTORIES, axis=1)
    test_rng = np.random.default_rng(SEED)
    truth = residual_system.simulate(test_initial, TEST_STEPS, test_rng)
    lifted = residual_model.lift(test_initial)
    estimate = np.empty_like(truth)
    for k in range(TEST_STEPS + 1):
        estimate[k] = lifted[:2]
        if k < TEST_STEPS:
            lifted = learned.A @ lifted
            lifted += residual_mean[:, None] + noise_factor @ test_rng.standard_normal(lifted.shape)

    def statistics(paths: np.ndarray) -> np.ndarray:
        mean, variance = paths.mean(axis=2), paths.var(axis=2)
        return np.column_stack((mean[:, 0], variance[:, 0], mean[:, 1], variance[:, 1]))

    details = dict(training_trajectories=RESIDUAL_TRAIN_TRAJECTORIES,
                   training_steps=TRAIN_STEPS, training_transitions=current.shape[1],
                   n_rbf=N_RBF,
                   edmd_relative_residual=float(learned.relative_residual),
                   spectral_radius=float(np.max(np.abs(np.linalg.eigvals(learned.A)))),
                   fit_seconds=fit_seconds)
    model_data = dict(A=learned.A, centers=residual_model.centers,
                      residual_mean=residual_mean, residual_covariance=residual_covariance)
    return statistics(truth), statistics(estimate), details, model_data

