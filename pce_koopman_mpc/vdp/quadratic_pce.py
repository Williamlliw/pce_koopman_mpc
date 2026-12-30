"""Vectorized exact degree-two Hermite Galerkin recursion for Van der Pol.

At time k, each state is represented as mean + linear*xi + xi.T*Q*xi-tr(Q),
where Q is symmetric.  Gaussian integration by parts supplies the Galerkin
coefficients of x1**2*x2 without constructing a four-basis tensor.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class QuadraticState:
    mean_x1: np.ndarray
    linear_x1: np.ndarray
    quadratic_x1: np.ndarray
    mean_x2: np.ndarray
    linear_x2: np.ndarray
    quadratic_x2: np.ndarray

    def statistics(self) -> np.ndarray:
        var_x1 = np.sum(self.linear_x1**2, axis=1) + 2.0 * np.sum(self.quadratic_x1**2, axis=(1, 2))
        var_x2 = np.sum(self.linear_x2**2, axis=1) + 2.0 * np.sum(self.quadratic_x2**2, axis=(1, 2))
        return np.column_stack((self.mean_x1, var_x1, self.mean_x2, var_x2))

    def covariance(self) -> np.ndarray:
        """Return the only independent centered mixed moment of total order two."""
        return (np.sum(self.linear_x1 * self.linear_x2, axis=1)
                + 2.0 * np.einsum("bij,bji->b", self.quadratic_x1, self.quadratic_x2))

    def mixed_moments(self) -> np.ndarray:
        """Return centered q11, q21, q12, q31, q22, q13 exactly."""
        a, Q = self.linear_x1, self.quadratic_x1
        b, R = self.linear_x2, self.quadratic_x2
        Q2, R2, QR = Q @ Q, R @ R, Q @ R

        def bilinear(left: np.ndarray, matrix: np.ndarray,
                     right: np.ndarray) -> np.ndarray:
            return np.einsum("bi,bij,bj->b", left, matrix, right)

        def trace_product(left: np.ndarray, right: np.ndarray) -> np.ndarray:
            return np.einsum("bij,bji->b", left, right)

        var_x = np.sum(a * a, axis=1) + 2.0 * trace_product(Q, Q)
        var_y = np.sum(b * b, axis=1) + 2.0 * trace_product(R, R)
        q11 = np.sum(a * b, axis=1) + 2.0 * trace_product(Q, R)
        q21 = (2.0 * bilinear(a, R, a) + 4.0 * bilinear(a, Q, b)
               + 8.0 * trace_product(Q2, R))
        q12 = (2.0 * bilinear(b, Q, b) + 4.0 * bilinear(b, R, a)
               + 8.0 * trace_product(Q, R2))

        k31 = (48.0 * trace_product(Q2 @ Q, R)
               + 24.0 * bilinear(a, Q @ R, a)
               + 24.0 * bilinear(a, Q2, b))
        k13 = (48.0 * trace_product(Q, R2 @ R)
               + 24.0 * bilinear(b, R @ Q, b)
               + 24.0 * bilinear(b, R2, a))
        k22 = (32.0 * trace_product(Q2, R2)
               + 16.0 * trace_product(QR, QR)
               + 8.0 * bilinear(a, R2, a)
               + 8.0 * bilinear(b, Q2, b)
               + 16.0 * bilinear(a, Q @ R + R @ Q, b))
        q31 = k31 + 3.0 * var_x * q11
        q22 = k22 + var_x * var_y + 2.0 * q11 * q11
        q13 = k13 + 3.0 * var_y * q11
        return np.column_stack((q11, q21, q12, q31, q22, q13))


def _outer(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    return x[:, :, None] * y[:, None, :]


class QuadraticVanDerPolPCE:
    """Batch degree-two intrusive Galerkin model for independent Wiener steps."""

    def __init__(self, mu: float = 1.0, noise_intensity: float = 0.1,
                 dt: float = 0.05) -> None:
        if dt <= 0 or noise_intensity < 0:
            raise ValueError("dt must be positive and noise intensity nonnegative")
        self.mu = float(mu)
        self.noise_intensity = float(noise_intensity)
        self.dt = float(dt)

    @staticmethod
    def initial(states: np.ndarray) -> QuadraticState:
        states = np.asarray(states, dtype=float)
        if states.ndim != 2 or states.shape[1] != 2:
            raise ValueError("initial states must have shape (trajectories, 2)")
        count = len(states)
        zero_linear = np.zeros((count, 0))
        zero_quadratic = np.zeros((count, 0, 0))
        return QuadraticState(states[:, 0].copy(), zero_linear.copy(), zero_quadratic.copy(),
                              states[:, 1].copy(), zero_linear.copy(), zero_quadratic.copy())

    def step(self, state: QuadraticState) -> QuadraticState:
        A, a, Q = state.mean_x1, state.linear_x1, state.quadratic_x1
        B, b, R = state.mean_x2, state.linear_x2, state.quadratic_x2
        Q2 = Q @ Q
        Qb, Qa = (Q @ b[..., None])[..., 0], (Q @ a[..., None])[..., 0]
        Ra = (R @ a[..., None])[..., 0]
        variance_x = np.sum(a * a, axis=1) + 2.0 * np.sum(Q * Q, axis=(1, 2))
        covariance = np.sum(a * b, axis=1) + 2.0 * np.sum(Q * R, axis=(1, 2))
        mean_xy = A * B + covariance
        mean_x2 = A * A + variance_x
        mean_cubic = mean_x2 * B + 2.0 * A * covariance
        mean_cubic += 2.0 * np.sum(a * Ra, axis=1)
        mean_cubic += 4.0 * np.sum(a * Qb, axis=1)
        mean_cubic += 8.0 * np.sum(Q2 * R, axis=(1, 2))

        mean_xi_xy = B[:, None] * a + A[:, None] * b + 2.0 * Qb + 2.0 * Ra
        mean_xi_x2 = 2.0 * A[:, None] * a + 4.0 * Qa
        linear_cubic = (2.0 * a * mean_xy[:, None]
                        + 4.0 * (Q @ mean_xi_xy[..., None])[..., 0]
                        + b * mean_x2[:, None]
                        + 2.0 * (R @ mean_xi_x2[..., None])[..., 0])

        s_xxy = (B[:, None, None] * _outer(a, a)
                 + 2.0 * _outer(a, Qb) + 2.0 * _outer(Qb, a)
                 + 4.0 * B[:, None, None] * Q2 + 8.0 * (Q @ R @ Q))
        s_yx = (A[:, None, None] * _outer(b, a)
                + 2.0 * _outer(b, Qa) + 2.0 * _outer(Ra, a)
                + 4.0 * A[:, None, None] * (R @ Q) + 8.0 * (R @ Q2))
        hessian_cubic = (2.0 * s_xxy + 2.0 * (s_yx + s_yx.transpose(0, 2, 1))
                         + 4.0 * mean_xy[:, None, None] * Q
                         + 2.0 * mean_x2[:, None, None] * R)
        quadratic_cubic = hessian_cubic / 2.0

        next_A = A + self.dt * B
        next_B = B + self.dt * (self.mu * (B - mean_cubic) - A)
        next_a = np.pad(a + self.dt * b, ((0, 0), (0, 1)))
        next_b = np.pad(b + self.dt * (self.mu * (b - linear_cubic) - a),
                        ((0, 0), (0, 1)))
        next_b[:, -1] = self.noise_intensity * np.sqrt(self.dt)
        next_Q = np.pad(Q + self.dt * R, ((0, 0), (0, 1), (0, 1)))
        next_R = np.pad(R + self.dt * (self.mu * (R - quadratic_cubic) - Q),
                        ((0, 0), (0, 1), (0, 1)))
        return QuadraticState(next_A, next_a, next_Q, next_B, next_b, next_R)

    def simulate(self, initials: np.ndarray, steps: int) -> np.ndarray:
        if steps < 0:
            raise ValueError("steps must be nonnegative")
        state = self.initial(initials)
        statistics = np.empty((len(initials), steps + 1, 4))
        for k in range(steps + 1):
            statistics[:, k] = state.statistics()
            if k < steps:
                state = self.step(state)
        return statistics

    def simulate_with_mixed(self, initials: np.ndarray, steps: int) -> np.ndarray:
        """Stream PCE coefficients and return four marginal plus six mixed moments."""
        if steps < 0:
            raise ValueError("steps must be nonnegative")
        state = self.initial(initials)
        statistics = np.empty((len(initials), steps + 1, 10))
        for k in range(steps + 1):
            statistics[:, k, :4] = state.statistics()
            statistics[:, k, 4:] = state.mixed_moments()
            if k < steps:
                state = self.step(state)
        return statistics

    def simulate_with_covariance(self, initials: np.ndarray, steps: int) -> np.ndarray:
        """Stream coefficients and return [mean1, var1, mean2, var2, q11]."""
        if steps < 0:
            raise ValueError("steps must be nonnegative")
        state = self.initial(initials)
        statistics = np.empty((len(initials), steps + 1, 5))
        for k in range(steps + 1):
            statistics[:, k, :4] = state.statistics()
            statistics[:, k, 4] = state.covariance()
            if k < steps:
                state = self.step(state)
        return statistics
