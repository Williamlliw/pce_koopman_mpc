"""Euler--Maruyama model of the stochastic lunar-landing hopper."""

from __future__ import annotations

import numpy as np


class Hopper:
    """Vectorized form of the stochastic hopper SDE.

    States are ordered as ``[x(3), v(3), m, phi, psi]``.  A state may be a
    single vector with shape ``(9,)`` or an ensemble with shape ``(9, N)``.
    Controls are ordered as ``[F_com, phi_com, psi_com]``.
    """

    state_names = ("x1", "x2", "x3", "v1", "v2", "v3", "m", "phi", "psi")
    state_size = 9
    control_size = 3
    position_slice = slice(0, 3)
    velocity_slice = slice(3, 6)
    mass_index = 6
    attitude_slice = slice(7, 9)

    def __init__(
        self,
        *,
        initial_mass: float = 450.0,
        specific_impulse: float = 300.0,
        lunar_gravity: float = 1.62,
        earth_gravity: float = 9.81,
        attitude_time_constant: float = 0.2,
        thrust_noise_std: float = 60.0,
        pitch_noise_std: float = 0.1,
        yaw_noise_std: float = 0.1,
        sample_time: float = 0.05,
        final_time: float = 15.0,
        monte_carlo_samples: int = 1000,
        random_seed: int = 42,
    ) -> None:
        self.initial_mass = float(initial_mass)
        self.specific_impulse = float(specific_impulse)
        self.lunar_gravity = float(lunar_gravity)
        self.earth_gravity = float(earth_gravity)
        self.attitude_time_constant = float(attitude_time_constant)
        # Retain the public attribute name for compatibility.  Its physical
        # meaning is the continuous-time white-noise intensity [N sqrt(s)],
        # not the standard deviation of an interval-average thrust sample.
        self.thrust_noise_std = float(thrust_noise_std)
        self.pitch_noise_std = float(pitch_noise_std)
        self.yaw_noise_std = float(yaw_noise_std)
        self.sample_time = float(sample_time)
        self.final_time = float(final_time)
        self.monte_carlo_samples = int(monte_carlo_samples)
        self.random_seed = int(random_seed)
        self.rng = np.random.default_rng(self.random_seed)

        if self.initial_mass <= 0.0:
            raise ValueError("initial_mass must be positive")
        if self.specific_impulse <= 0.0 or self.lunar_gravity <= 0.0 or self.earth_gravity <= 0.0:
            raise ValueError("specific_impulse, lunar_gravity, and earth_gravity must be positive")
        if self.attitude_time_constant <= 0.0 or self.sample_time <= 0.0:
            raise ValueError("time constants must be positive")
        if self.thrust_noise_std < 0.0:
            raise ValueError("thrust white-noise intensity must be nonnegative")
        if self.pitch_noise_std < 0.0 or self.yaw_noise_std < 0.0:
            raise ValueError("attitude white-noise intensities must be nonnegative")
        if self.final_time <= 0.0 or self.monte_carlo_samples < 2:
            raise ValueError("final_time must be positive and at least two samples are required")

        steps = self.final_time / self.sample_time
        if not np.isclose(steps, round(steps)):
            raise ValueError("final_time must be an integer multiple of sample_time")
        self.n_steps = int(round(steps))

    @property
    def initial_state(self) -> np.ndarray:
        """Return the deterministic hopper initial state."""
        return np.array(
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, self.initial_mass, np.pi / 2.0, 0.0]
        )

    @staticmethod
    def control_input(time: float) -> np.ndarray:
        """Return ``[F_com, phi_com, psi_com]`` at the supplied time."""
        thrust = 3000.0 + 100.0 * np.sin(2.0 * np.pi * time / 20.0)
        pitch = np.pi / 2.0 + 0.5 * np.sin(2.0 * np.pi * time / 10.0)
        return np.array([thrust, pitch, 0.5])

    def reset_rng(self, random_seed: int | None = None) -> None:
        """Reset the process-noise generator for a reproducible simulation."""
        seed = self.random_seed if random_seed is None else int(random_seed)
        self.rng = np.random.default_rng(seed)

    def thrust_direction(self, state: np.ndarray) -> np.ndarray:
        """Evaluate ``f(theta)`` for one state or an ensemble of states."""
        ensemble, squeeze = self._state_as_ensemble(state)
        mass = ensemble[self.mass_index : self.mass_index + 1, :]
        if np.any(mass <= 0.0):
            raise ValueError("hopper mass must remain positive")
        phi = ensemble[7:8, :]
        psi = ensemble[8:9, :]
        direction = np.vstack(
            (
                np.cos(phi) * np.cos(psi),
                np.sin(phi) * np.cos(psi),
                -np.sin(psi),
            )
        ) / mass
        return direction[:, 0] if squeeze else direction

    def sde(self, state: np.ndarray, control: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return the SDE drift and three-Wiener diffusion matrix.

        The Wiener channels are ordered as ``[thrust, pitch, yaw]``.  For a
        scalar state, the diffusion shape is ``(9, 3)``; for an ensemble it is
        ``(9, 3, N)``.  The thrust channel acts on velocity, while the pitch
        and yaw channels act additively on the corresponding attitude states.
        """
        ensemble, squeeze = self._state_as_ensemble(state)
        control_ensemble = self._control_as_ensemble(control, ensemble.shape[1])
        direction = np.asarray(self.thrust_direction(ensemble))

        drift = np.zeros_like(ensemble)
        drift[self.position_slice, :] = ensemble[self.velocity_slice, :]
        drift[self.velocity_slice, :] = direction * control_ensemble[0:1, :]
        drift[4, :] -= self.lunar_gravity
        drift[self.mass_index, :] = -control_ensemble[0, :] / (
            self.specific_impulse * self.earth_gravity
        )
        drift[self.attitude_slice, :] = (
            control_ensemble[1:3, :] - ensemble[self.attitude_slice, :]
        ) / self.attitude_time_constant

        diffusion = np.zeros((self.state_size, 3, ensemble.shape[1]))
        diffusion[self.velocity_slice, 0, :] = self.thrust_noise_std * direction
        diffusion[7, 1, :] = self.pitch_noise_std
        diffusion[8, 2, :] = self.yaw_noise_std
        if squeeze:
            return drift[:, 0], diffusion[:, :, 0]
        return drift, diffusion

    def dynamics(
        self,
        state: np.ndarray,
        control: np.ndarray,
        *,
        return_actual_thrust: bool = False,
        standard_normal: np.ndarray | None = None,
    ) -> np.ndarray | tuple[np.ndarray, float | np.ndarray]:
        """Advance the SDE one step with the Euler--Maruyama method.

        The sampled interval-average thrust is lower-bounded at zero before it
        is applied to the velocity dynamics.  This discrete actuator behavior
        is intentionally local to this sampled plant propagation; ``sde`` and
        the PCE model retain the unbounded Gaussian disturbance.  Mass flow
        remains based on commanded thrust as specified by the continuous model.

        With ``return_actual_thrust=True``, also return the bounded thrust that
        drives the state update.  Before saturation, its disturbance standard
        deviation is the continuous-time white-noise intensity divided by
        ``sqrt(sample_time)``.  The default return type is unchanged for all
        stage-1 and stage-2 callers.
        """
        ensemble, squeeze = self._state_as_ensemble(state)
        control_ensemble = self._control_as_ensemble(control, ensemble.shape[1])
        drift, _ = self.sde(ensemble, control_ensemble)
        if standard_normal is None:
            standard_normal_array = self.rng.standard_normal((3, ensemble.shape[1]))
        else:
            standard_normal_array = np.asarray(standard_normal, dtype=float)
            expected_shape = (3, ensemble.shape[1])
            if standard_normal_array.shape == (3,) and ensemble.shape[1] == 1:
                standard_normal_array = standard_normal_array.reshape(3, 1)
            if standard_normal_array.shape != expected_shape:
                raise ValueError(
                    "standard_normal must have shape "
                    f"{expected_shape}, got {standard_normal_array.shape}"
                )
            if not np.all(np.isfinite(standard_normal_array)):
                raise ValueError("standard_normal must contain only finite values")
        unconstrained_thrust = (
            control_ensemble[0, :]
            + self.thrust_noise_std
            / np.sqrt(self.sample_time)
            * standard_normal_array[0, :]
        )
        actual_thrust = np.maximum(unconstrained_thrust, 0.0)

        # ``drift`` still supplies position, mass, and attitude updates.  Write
        # velocity explicitly so its thrust term is exactly zero whenever the
        # bounded interval-average thrust is zero.
        direction = np.asarray(self.thrust_direction(ensemble))
        next_state = ensemble + drift * self.sample_time
        next_state[self.velocity_slice, :] = (
            ensemble[self.velocity_slice, :]
            + direction * actual_thrust[None, :] * self.sample_time
        )
        next_state[4, :] -= self.lunar_gravity * self.sample_time
        next_state[7, :] += (
            self.pitch_noise_std
            * np.sqrt(self.sample_time)
            * standard_normal_array[1, :]
        )
        next_state[8, :] += (
            self.yaw_noise_std
            * np.sqrt(self.sample_time)
            * standard_normal_array[2, :]
        )
        returned_state = next_state[:, 0] if squeeze else next_state
        if not return_actual_thrust:
            return returned_state
        return returned_state, float(actual_thrust[0]) if squeeze else actual_thrust

    @classmethod
    def _state_as_ensemble(cls, state: np.ndarray) -> tuple[np.ndarray, bool]:
        array = np.asarray(state, dtype=float)
        if array.ndim == 1:
            if array.shape != (cls.state_size,):
                raise ValueError(f"state must have shape ({cls.state_size},) or ({cls.state_size}, N)")
            return array.reshape(cls.state_size, 1), True
        if array.ndim != 2 or array.shape[0] != cls.state_size:
            raise ValueError(f"state must have shape ({cls.state_size},) or ({cls.state_size}, N)")
        return array, False

    @classmethod
    def _control_as_ensemble(cls, control: np.ndarray, count: int) -> np.ndarray:
        array = np.asarray(control, dtype=float)
        if array.ndim == 1:
            if array.shape != (cls.control_size,):
                raise ValueError(f"control must contain {cls.control_size} entries")
            array = array.reshape(cls.control_size, 1)
        if array.ndim != 2 or array.shape[0] != cls.control_size:
            raise ValueError(f"control must have shape ({cls.control_size},) or ({cls.control_size}, N)")
        if array.shape[1] not in (1, count):
            raise ValueError("control trajectory count must be one or match the state ensemble")
        return np.broadcast_to(array, (cls.control_size, count))
