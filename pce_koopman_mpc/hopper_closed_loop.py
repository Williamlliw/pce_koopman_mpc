"""Frozen stage-2 bilinear Koopman configuration for stage-3 MPC.

This module owns the experiment's state definition, normalization bounds,
lifting parameters, and physical training-data generator. Its defaults match
the completed stage-2 model, but they can be changed here without modifying
or importing either stage-2 experiment module.
"""

from __future__ import annotations

import numpy as np

from pce_koopman_mpc.koopman import KoopmanModel
from pce_koopman_mpc.hopper import Hopper
from pce_koopman_mpc.hopper_pce import HopperPCE


# Statistical-state layout and control dimension.
PCE_KOOPMAN_STATE_SIZE = 17
PCE_KOOPMAN_CONTROL_SIZE = 3

POSITION = slice(0, 3)
VELOCITY = slice(3, 6)
MASS = 6
ATTITUDE = slice(7, 9)
POSITION_STD = slice(9, 12)
VELOCITY_STD = slice(12, 15)
ATTITUDE_STD = slice(15, 17)


# Physical ranges used by this experiment's selective normalization.
STATE_LOWER_BOUND = np.array(
    [
        -1000.0,
        -1000.0,
        -1000.0,
        -50.0,
        -50.0,
        -50.0,
        0.0,
        np.pi / 6.0,
        -np.pi / 3.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
    ]
)
STATE_UPPER_BOUND = np.array(
    [
        1000.0,
        1000.0,
        1000.0,
        50.0,
        50.0,
        50.0,
        450.0,
        5.0 * np.pi / 6.0,
        np.pi / 3.0,
        10.0,
        10.0,
        10.0,
        3.0,
        3.0,
        3.0,
        1.0,
        1.0,
    ]
)
INPUT_LOWER_BOUND = np.array([0.0, 0.0, -np.pi / 2.0])
INPUT_UPPER_BOUND = np.array([4000.0, np.pi, np.pi / 2.0])

TRAINING_INITIAL_MEAN_LOWER_BOUND = STATE_LOWER_BOUND[: Hopper.state_size].copy()
TRAINING_INITIAL_MEAN_LOWER_BOUND[MASS] = 300.0
TRAINING_INITIAL_MEAN_UPPER_BOUND = STATE_UPPER_BOUND[: Hopper.state_size].copy()


# RBF allocation. These values are local to the bilinear experiment.
VELOCITY_RBF_COUNT = 30
ATTITUDE_RBF_COUNT = 40
POSITION_STD_RBF_COUNT = 30
VELOCITY_STD_RBF_COUNT = 30
MASS_RBF_COUNT = 10
ATTITUDE_STD_RBF_COUNT = 30
MASS_RECIPROCAL_OBSERVABLE_SIZE = 1

PCE_KOOPMAN_RBF_SIZE = (
    VELOCITY_RBF_COUNT
    + ATTITUDE_RBF_COUNT
    + POSITION_STD_RBF_COUNT
    + VELOCITY_STD_RBF_COUNT
    + MASS_RBF_COUNT
    + ATTITUDE_STD_RBF_COUNT
)
PCE_KOOPMAN_LIFT_SIZE = (
    PCE_KOOPMAN_STATE_SIZE
    + PCE_KOOPMAN_RBF_SIZE
    + MASS_RECIPROCAL_OBSERVABLE_SIZE
    + 1
)

# The final lifted coordinate is the constant observable and is excluded from
# state-control products to avoid duplicating the direct input block.
PCE_KOOPMAN_INTERACTION_STATE_SIZE = PCE_KOOPMAN_LIFT_SIZE - 1
PCE_KOOPMAN_BILINEAR_REGRESSOR_SIZE = (
    PCE_KOOPMAN_LIFT_SIZE
    + PCE_KOOPMAN_CONTROL_SIZE * PCE_KOOPMAN_INTERACTION_STATE_SIZE
    + PCE_KOOPMAN_CONTROL_SIZE
)


def attitude_trigonometric_observables(state: np.ndarray) -> np.ndarray:
    """Return ``p_theta = [cos(theta); sin(theta)]`` in physical radians."""
    attitude = state[ATTITUDE, :]
    return np.vstack((np.cos(attitude), np.sin(attitude)))


def inverse_physical_mass_observable(
    model: KoopmanModel, state: np.ndarray
) -> np.ndarray:
    """Return the reciprocal physical mass in ``kg^-1`` for state columns."""
    normalized_min, normalized_max = model.state_range
    normalized_mass = state[MASS : MASS + 1, :]
    physical_mass = STATE_LOWER_BOUND[MASS] + (
        STATE_UPPER_BOUND[MASS] - STATE_LOWER_BOUND[MASS]
    ) * (
        (normalized_mass - normalized_min) / (normalized_max - normalized_min)
    )
    if np.any(physical_mass <= 0.0):
        raise ValueError("reciprocal mass observable requires positive mass")
    return 1.0 / physical_mass


class HopperPCELift:
    """Build the bilinear experiment's hopper-specific observables."""

    def __init__(self, random_seed: int = 42) -> None:
        rng = np.random.RandomState(random_seed)
        self.velocity_centers = self._normalized_centers(
            rng, VELOCITY.stop - VELOCITY.start, VELOCITY_RBF_COUNT
        )
        self.attitude_centers = self._bounded_centers(
            rng,
            STATE_LOWER_BOUND[ATTITUDE],
            STATE_UPPER_BOUND[ATTITUDE],
            ATTITUDE_RBF_COUNT,
        )
        self.position_std_centers = self._normalized_centers(
            rng, POSITION_STD.stop - POSITION_STD.start, POSITION_STD_RBF_COUNT
        )
        self.velocity_std_centers = self._normalized_centers(
            rng, VELOCITY_STD.stop - VELOCITY_STD.start, VELOCITY_STD_RBF_COUNT
        )
        self.mass_centers = self._normalized_centers(rng, 1, MASS_RBF_COUNT)
        # Append the new group after the original five groups so their
        # seeded centers remain unchanged.
        self.attitude_std_centers = self._normalized_centers(
            rng,
            ATTITUDE_STD.stop - ATTITUDE_STD.start,
            ATTITUDE_STD_RBF_COUNT,
        )

    def __call__(self, model: KoopmanModel, state: np.ndarray) -> np.ndarray:
        """Return the complete lifted state for state columns."""
        return np.vstack(
            (
                state,
                model.rbf(state[VELOCITY, :], self.velocity_centers),
                model.rbf(state[ATTITUDE, :], self.attitude_centers),
                model.rbf(state[POSITION_STD, :], self.position_std_centers),
                model.rbf(state[VELOCITY_STD, :], self.velocity_std_centers),
                model.rbf(state[MASS : MASS + 1, :], self.mass_centers),
                model.rbf(state[ATTITUDE_STD, :], self.attitude_std_centers),
                inverse_physical_mass_observable(model, state),
                np.ones((1, state.shape[1]), dtype=state.dtype),
            )
        )

    @staticmethod
    def _normalized_centers(
        rng: np.random.RandomState, dimension: int, count: int
    ) -> np.ndarray:
        return 2.0 * rng.rand(dimension, count) - 1.0

    @staticmethod
    def _bounded_centers(
        rng: np.random.RandomState,
        lower: np.ndarray,
        upper: np.ndarray,
        count: int,
    ) -> np.ndarray:
        return (
            (upper - lower)[:, None] * rng.rand(lower.size, count)
            + lower[:, None]
        )


def statistics_state(mean: np.ndarray, standard_deviation: np.ndarray) -> np.ndarray:
    """Pack nine PCE means and eight Koopman deviations into the 17-D state."""
    mean_array = np.asarray(mean, dtype=float)
    std_array = np.asarray(standard_deviation, dtype=float)
    if mean_array.shape != (Hopper.state_size,):
        raise ValueError(f"mean must have shape ({Hopper.state_size},)")
    if std_array.shape != (HopperPCE.random_state_size,):
        raise ValueError(
            f"standard_deviation must have shape ({HopperPCE.random_state_size},)"
        )
    # Mass is deterministic and its zero standard deviation is intentionally
    # omitted from the Koopman state.
    return np.concatenate((mean_array, std_array[:6], std_array[7:9]))


def initial_statistics_state(hopper: Hopper) -> np.ndarray:
    """Return the deterministic hopper initial condition in 17-D form."""
    return statistics_state(
        hopper.initial_state, np.zeros(HopperPCE.random_state_size)
    )


def build_hopper_koopman_model(random_seed: int = 42) -> KoopmanModel:
    """Build this experiment's normalized model and local custom lift."""
    lift_fun = HopperPCELift(random_seed=random_seed)
    return KoopmanModel(
        nx=PCE_KOOPMAN_STATE_SIZE,
        ny=PCE_KOOPMAN_STATE_SIZE,
        nu=PCE_KOOPMAN_CONTROL_SIZE,
        n_rbf=PCE_KOOPMAN_RBF_SIZE,
        rbf_type="thinplate",
        state_range=(-1.0, 1.0),
        input_range=(-1.0, 1.0),
        nd=0,
        random_seed=random_seed,
        physical_state_range=(STATE_LOWER_BOUND, STATE_UPPER_BOUND),
        physical_input_range=(INPUT_LOWER_BOUND, INPUT_UPPER_BOUND),
        state_passthrough_indices=tuple(range(ATTITUDE.start, ATTITUDE.stop))
        + tuple(range(POSITION_STD.start, VELOCITY_STD.stop))
        + tuple(range(ATTITUDE_STD.start, ATTITUDE_STD.stop)),
        input_passthrough_indices=(1, 2),
        lift_fun=lift_fun,
        n_lift=PCE_KOOPMAN_LIFT_SIZE,
    )


class HopperPCETrainingDynamics:
    """Propagate hidden PCE coefficients while exposing 17-D statistics."""

    def __init__(self, pce: HopperPCE) -> None:
        self.pce = pce
        self._coefficients: list[np.ndarray] | None = None
        self._step = 0

    @property
    def step(self) -> int:
        return self._step

    def reset(self) -> None:
        """Forget hidden coefficients and restart at step zero."""
        self._coefficients = None
        self._step = 0

    def __call__(self, state: np.ndarray, control: np.ndarray) -> np.ndarray:
        states = np.asarray(state, dtype=float)
        controls = np.asarray(control, dtype=float)
        if states.ndim != 2 or states.shape[0] != PCE_KOOPMAN_STATE_SIZE:
            raise ValueError(
                f"state must have shape ({PCE_KOOPMAN_STATE_SIZE}, N)"
            )
        if controls.ndim != 2 or controls.shape != (
            PCE_KOOPMAN_CONTROL_SIZE,
            states.shape[1],
        ):
            raise ValueError(
                "control must have shape "
                f"({PCE_KOOPMAN_CONTROL_SIZE}, {states.shape[1]})"
            )
        if self._step >= self.pce.n_steps:
            raise IndexError("training trajectory exceeds the PCE time horizon")

        if self._coefficients is None:
            if not np.allclose(states[POSITION_STD.start :, :], 0.0, atol=1e-12):
                raise ValueError("PCE training trajectories must start at zero deviation")
            self._coefficients = []
            for trajectory in range(states.shape[1]):
                coefficients = np.zeros(
                    (self.pce.state_size, self.pce.coefficient_size), dtype=float
                )
                coefficients[:, 0] = states[: self.pce.state_size, trajectory]
                self._coefficients.append(coefficients)
        elif len(self._coefficients) != states.shape[1]:
            raise ValueError("trajectory count changed without resetting the adapter")

        following = np.zeros_like(states)
        for trajectory, coefficients in enumerate(self._coefficients):
            next_coefficients, mean, standard_deviation = self.pce.dynamics(
                coefficients, controls[:, trajectory], self._step
            )
            self._coefficients[trajectory] = next_coefficients
            following[:, trajectory] = statistics_state(mean, standard_deviation)
        self._step += 1
        return following


def generate_hopper_training_data(
    transition: HopperPCETrainingDynamics,
    *,
    n_steps: int,
    n_trajectories: int,
    random_seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate physical-unit PCE transitions from random mean states."""
    if n_steps < 1 or n_steps > transition.pce.n_steps:
        raise ValueError(f"n_steps must lie in [1, {transition.pce.n_steps}]")
    if n_trajectories < 1:
        raise ValueError("n_trajectories must be positive")

    rng = np.random.RandomState(random_seed)
    initial_mean = (
        (TRAINING_INITIAL_MEAN_UPPER_BOUND - TRAINING_INITIAL_MEAN_LOWER_BOUND)[
            :, None
        ]
        * rng.rand(Hopper.state_size, n_trajectories)
        + TRAINING_INITIAL_MEAN_LOWER_BOUND[:, None]
    )
    current_state = np.vstack(
        (
            initial_mean,
            np.zeros(
                (PCE_KOOPMAN_STATE_SIZE - Hopper.state_size, n_trajectories)
            ),
        )
    )
    sample_count = n_steps * n_trajectories
    inputs = (
        (INPUT_UPPER_BOUND - INPUT_LOWER_BOUND)[:, None]
        * rng.rand(PCE_KOOPMAN_CONTROL_SIZE, sample_count)
        + INPUT_LOWER_BOUND[:, None]
    )
    current = np.empty((PCE_KOOPMAN_STATE_SIZE, sample_count))
    following = np.empty_like(current)

    transition.reset()
    for step in range(n_steps):
        block = slice(step * n_trajectories, (step + 1) * n_trajectories)
        current[:, block] = current_state
        next_state = transition(current_state, inputs[:, block])
        if not np.all(np.isfinite(next_state)):
            raise ValueError("generated physical state contains NaN or infinity")
        following[:, block] = next_state
        current_state = next_state
    return current, following, inputs


def normalize_hopper_training_data(
    model: KoopmanModel,
    current: np.ndarray,
    following: np.ndarray,
    inputs: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Normalize physical data matrices in three batch operations."""
    return (
        model.normalize_state(current),
        model.normalize_state(following),
        model.normalize_input(inputs),
    )


__all__ = [
    "ATTITUDE",
    "ATTITUDE_STD",
    "ATTITUDE_RBF_COUNT",
    "ATTITUDE_STD_RBF_COUNT",
    "INPUT_LOWER_BOUND",
    "INPUT_UPPER_BOUND",
    "MASS",
    "MASS_RECIPROCAL_OBSERVABLE_SIZE",
    "MASS_RBF_COUNT",
    "PCE_KOOPMAN_BILINEAR_REGRESSOR_SIZE",
    "PCE_KOOPMAN_CONTROL_SIZE",
    "PCE_KOOPMAN_INTERACTION_STATE_SIZE",
    "PCE_KOOPMAN_LIFT_SIZE",
    "PCE_KOOPMAN_RBF_SIZE",
    "PCE_KOOPMAN_STATE_SIZE",
    "POSITION",
    "POSITION_STD",
    "POSITION_STD_RBF_COUNT",
    "HopperPCELift",
    "HopperPCETrainingDynamics",
    "STATE_LOWER_BOUND",
    "STATE_UPPER_BOUND",
    "TRAINING_INITIAL_MEAN_LOWER_BOUND",
    "TRAINING_INITIAL_MEAN_UPPER_BOUND",
    "VELOCITY",
    "VELOCITY_RBF_COUNT",
    "VELOCITY_STD",
    "VELOCITY_STD_RBF_COUNT",
    "attitude_trigonometric_observables",
    "build_hopper_koopman_model",
    "generate_hopper_training_data",
    "initial_statistics_state",
    "inverse_physical_mass_observable",
    "normalize_hopper_training_data",
    "statistics_state",
]
