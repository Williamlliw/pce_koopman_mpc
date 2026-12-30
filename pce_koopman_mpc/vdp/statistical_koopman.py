"""Four-statistic EDMD model for the process-noise Van der Pol experiment."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import pinv

from pce_koopman_mpc.koopman import KoopmanModel


@dataclass(frozen=True)
class VarianceCoordinates:
    """Map [mean1, var1, mean2, var2] to EDMD coordinates."""

    x1_variance_range: tuple[float, float] = (0.0, 0.14)
    x2_variance_range: tuple[float, float] = (0.0, 0.17)

    def __post_init__(self) -> None:
        for bounds in (self.x1_variance_range, self.x2_variance_range):
            if bounds[1] <= bounds[0]:
                raise ValueError("variance source ranges must increase")

    def transform(self, states: np.ndarray, inverse: bool = False) -> np.ndarray:
        result = np.array(states, dtype=float, copy=True)
        if result.shape[-1] != 4:
            raise ValueError("statistical states must have four coordinates")
        for index, bounds in ((1, self.x1_variance_range),
                              (3, self.x2_variance_range)):
            if inverse:
                result[..., index] = bounds[0] + (result[..., index] + 1.0) * (bounds[1] - bounds[0]) / 2.0
            else:
                result[..., index] = 2.0 * (result[..., index] - bounds[0]) / (bounds[1] - bounds[0]) - 1.0
        return result

    def normalize(self, states: np.ndarray) -> np.ndarray:
        return self.transform(states)

    def denormalize(self, states: np.ndarray) -> np.ndarray:
        return self.transform(states, inverse=True)


def variances_to_standard_deviations(states: np.ndarray) -> np.ndarray:
    """Convert [mean1, var1, mean2, var2, ...] without changing the input."""
    result = np.array(states, dtype=float, copy=True)
    if result.shape[-1] not in (4, 5):
        raise ValueError("expected four or five statistical coordinates")
    if np.any(result[..., [1, 3]] < -1e-12):
        raise ValueError("PCE variances must be nonnegative")
    result[..., [1, 3]] = np.sqrt(np.maximum(result[..., [1, 3]], 0.0))
    return result


@dataclass(frozen=True)
class StandardDeviationCoordinates(VarianceCoordinates):
    """Map [mean1, std1, mean2, std2] to EDMD coordinates."""

    x1_variance_range: tuple[float, float] = (0.0, 0.31)
    x2_variance_range: tuple[float, float] = (0.0, 0.34)


class StatisticalKoopman:
    """Reuse KoopmanModel's thin-plate lift and EDMD, with a fixed constant."""

    def __init__(self, n_rbf: int = 100, seed: int = 42,
                 state_dimension: int = 4) -> None:
        if n_rbf < 1:
            raise ValueError("n_rbf must be positive")
        if state_dimension < 1:
            raise ValueError("state_dimension must be positive")
        self.state_dimension = state_dimension
        # Draw a reproducible center set for the chosen dimension and count.
        rng = np.random.RandomState(seed)
        self.centers = rng.uniform(-1.0, 1.0, (state_dimension, n_rbf))

        def lift(model: KoopmanModel, states: np.ndarray) -> np.ndarray:
            return np.vstack((states, model.rbf(states, self.centers),
                              np.ones((1, states.shape[1]))))

        self.model = KoopmanModel(nx=state_dimension, ny=state_dimension, nu=1, n_rbf=n_rbf,
                                  rbf_type="thinplate", state_range=(-1.0, 1.0),
                                  input_range=(-1.0, 1.0), random_seed=seed,
                                  lift_fun=lift, n_lift=n_rbf + state_dimension + 1)
        self.matrix: np.ndarray | None = None
        self.relative_residual: float | None = None

    def fit(self, current: np.ndarray, following: np.ndarray) -> float:
        if current.shape != following.shape or current.ndim != 2 or current.shape[0] != self.state_dimension:
            raise ValueError("aligned training states have incorrect dimensions")
        result = self.model.fit(current, following, np.zeros((1, current.shape[1])))
        self.matrix = result.A.copy()
        self.matrix[-1, :] = 0.0
        self.matrix[-1, -1] = 1.0
        z = self.model.lift(current)
        z_next = self.model.lift(following)
        self.relative_residual = float(np.linalg.norm(z_next - self.matrix @ z) /
                                       np.linalg.norm(z_next))
        return self.relative_residual

    def fit_batched(self, current: np.ndarray, following: np.ndarray,
                    batch_size: int = 10000) -> float:
        """Accumulate the same unregularized EDMD normal equations by batch."""
        if current.shape != following.shape or current.ndim != 2 or current.shape[0] != self.state_dimension:
            raise ValueError("aligned training states have incorrect dimensions")
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        dimension = self.model.n_lift
        gram = np.zeros((dimension, dimension))
        cross = np.zeros_like(gram)
        for start in range(0, current.shape[1], batch_size):
            stop = min(start + batch_size, current.shape[1])
            z = self.model.lift(current[:, start:stop])
            z_next = self.model.lift(following[:, start:stop])
            gram += z @ z.T
            cross += z_next @ z.T
        self.matrix = cross @ pinv(gram)
        self.matrix[-1, :] = 0.0
        self.matrix[-1, -1] = 1.0
        error_square = reference_square = 0.0
        for start in range(0, current.shape[1], batch_size):
            stop = min(start + batch_size, current.shape[1])
            z = self.model.lift(current[:, start:stop])
            z_next = self.model.lift(following[:, start:stop])
            error_square += float(np.sum((z_next - self.matrix @ z) ** 2))
            reference_square += float(np.sum(z_next**2))
        self.relative_residual = float(np.sqrt(error_square / reference_square))
        return self.relative_residual

    def one_step(self, states: np.ndarray) -> np.ndarray:
        if self.matrix is None:
            raise RuntimeError("fit the EDMD model first")
        return (self.matrix @ self.model.lift(states))[:self.state_dimension]

    def rollout(self, initial: np.ndarray, steps: int) -> np.ndarray:
        if self.matrix is None:
            raise RuntimeError("fit the EDMD model first")
        z = self.model.lift(np.asarray(initial, dtype=float).reshape(self.state_dimension, 1))
        output = np.empty((steps + 1, self.state_dimension))
        output[0] = z[:self.state_dimension, 0]
        for k in range(steps):
            z = self.matrix @ z
            output[k + 1] = z[:self.state_dimension, 0]
        return output


class JointCoordinates:
    def __init__(self, marginal: StandardDeviationCoordinates, scale: np.ndarray):
        self.marginal = marginal
        self.scale = np.asarray(scale, dtype=float)
        if self.scale.shape != (1,) or np.any(self.scale <= 0):
            raise ValueError("one positive q11 scale required")

    def normalize(self, physical: np.ndarray) -> np.ndarray:
        if physical.shape[-1] != 5:
            raise ValueError("joint statistics must have five coordinates")
        return np.concatenate((self.marginal.normalize(physical[..., :4]),
                               physical[..., 4:] / self.scale), axis=-1)

    def denormalize(self, normalized: np.ndarray) -> np.ndarray:
        if normalized.shape[-1] != 5:
            raise ValueError("joint statistics must have five coordinates")
        return np.concatenate((self.marginal.denormalize(normalized[..., :4]),
                               normalized[..., 4:] * self.scale), axis=-1)

