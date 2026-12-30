"""First-order multivariate Hermite PCE model of the hopper SDE."""

from __future__ import annotations

import numpy as np

from pce_koopman_mpc.hopper import Hopper


class HopperPCE(Hopper):
    """Propagate the first-order multivariate Hermite PCE coefficients.

    Coefficients have shape ``(9, 3 * n_steps + 1)``.  Column zero is the
    mean.  For time step ``k``, the following three columns multiply
    ``[xi_k, eta_phi_k, eta_psi_k]`` respectively.
    """

    random_state_size = 9
    noise_channel_count = 3

    def __init__(self, hopper: Hopper) -> None:
        if not isinstance(hopper, Hopper):
            raise TypeError("hopper must be a Hopper instance")
        super().__init__(
            initial_mass=hopper.initial_mass,
            specific_impulse=hopper.specific_impulse,
            lunar_gravity=hopper.lunar_gravity,
            earth_gravity=hopper.earth_gravity,
            attitude_time_constant=hopper.attitude_time_constant,
            thrust_noise_std=hopper.thrust_noise_std,
            pitch_noise_std=hopper.pitch_noise_std,
            yaw_noise_std=hopper.yaw_noise_std,
            sample_time=hopper.sample_time,
            final_time=hopper.final_time,
            monte_carlo_samples=hopper.monte_carlo_samples,
            random_seed=hopper.random_seed,
        )

    def initial_coefficients(self) -> np.ndarray:
        """Return deterministic initial-state PCE coefficients."""
        coefficients = np.zeros((self.state_size, self.coefficient_size))
        coefficients[:, 0] = self.initial_state
        return coefficients

    @property
    def coefficient_size(self) -> int:
        return 1 + self.noise_channel_count * self.n_steps

    @staticmethod
    def _mode_index(step: int, channel: int) -> int:
        return 1 + 3 * step + channel

    def dynamics(
        self, coefficients: np.ndarray, control: np.ndarray, step: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Advance all coefficients and return ``(coefficients, mean, std)``.

        ``mean`` and ``std`` both contain all nine state components in the
        order ``[x, v, m, phi, psi]``.  The mass standard deviation remains
        zero because mass is driven only by commanded thrust.
        """
        current = np.asarray(coefficients, dtype=float)
        expected_shape = (self.state_size, self.coefficient_size)
        if current.shape != expected_shape:
            raise ValueError(f"coefficients must have shape {expected_shape}")
        if step < 0 or step >= self.n_steps:
            raise IndexError(f"step must lie in [0, {self.n_steps})")

        next_coefficients = current.copy()
        mean = current[:, 0]
        control_array = np.asarray(control, dtype=float)
        if control_array.shape != (self.control_size,):
            raise ValueError(f"control must have shape ({self.control_size},)")
        force_com, phi_com, psi_com = control_array
        dt = self.sample_time

        phi_mean, psi_mean = mean[self.attitude_slice]
        existing_modes = slice(1, 1 + 3 * step)
        phi_modes = current[7, existing_modes]
        psi_modes = current[8, existing_modes]
        phi_variance = float(np.sum(phi_modes[1::3] ** 2))
        psi_variance = float(np.sum(psi_modes[2::3] ** 2))
        rho = np.exp(-0.5 * (phi_variance + psi_variance))
        rho_psi = np.exp(-0.5 * psi_variance)
        h0 = np.array(
            [
                rho * np.cos(phi_mean) * np.cos(psi_mean),
                rho * np.sin(phi_mean) * np.cos(psi_mean),
                -rho_psi * np.sin(psi_mean),
            ]
        )

        h_phi = np.zeros((3, 3 * step))
        h_psi = np.zeros((3, 3 * step))
        for previous_step in range(step):
            phi_coefficient = current[7, self._mode_index(previous_step, 1)]
            psi_coefficient = current[8, self._mode_index(previous_step, 2)]
            h_phi[:, 3 * previous_step + 1] = phi_coefficient * rho * np.array(
                [
                    -np.sin(phi_mean) * np.cos(psi_mean),
                    np.cos(phi_mean) * np.cos(psi_mean),
                    0.0,
                ]
            )
            h_psi[:, 3 * previous_step + 2] = psi_coefficient * np.array(
                [
                    -rho * np.cos(phi_mean) * np.sin(psi_mean),
                    -rho * np.sin(phi_mean) * np.sin(psi_mean),
                    -rho_psi * np.cos(psi_mean),
                ]
            )

        # Explicit Euler: x_{k+1} uses v_k, including every existing mode.
        next_coefficients[self.position_slice, existing_modes] += (
            current[self.velocity_slice, existing_modes] * dt
        )
        next_coefficients[self.position_slice, 0] = (
            mean[self.position_slice] + mean[self.velocity_slice] * dt
        )

        # Mean dynamics use the zeroth Galerkin coefficient of h(theta).
        next_coefficients[self.velocity_slice, 0] = mean[self.velocity_slice] + (
            force_com / mean[self.mass_index] * h0
            - np.array([0.0, self.lunar_gravity, 0.0])
        ) * dt
        next_coefficients[self.mass_index, 0] = mean[self.mass_index] - (
            force_com / (self.specific_impulse * self.earth_gravity)
        ) * dt

        attitude_factor = 1.0 - dt / self.attitude_time_constant
        next_coefficients[7, 0] = attitude_factor * phi_mean + (
            1.0 - attitude_factor
        ) * phi_com
        next_coefficients[8, 0] = attitude_factor * psi_mean + (
            1.0 - attitude_factor
        ) * psi_com

        # Existing attitude modes decay through the attitude tracking model;
        # existing velocity attitude modes receive the projected thrust term.
        for previous_step in range(step):
            force_scale = force_com / mean[self.mass_index] * dt
            phi_mode = self._mode_index(previous_step, 1)
            psi_mode = self._mode_index(previous_step, 2)
            next_coefficients[7, phi_mode] = attitude_factor * current[7, phi_mode]
            next_coefficients[8, psi_mode] = attitude_factor * current[8, psi_mode]
            next_coefficients[self.velocity_slice, phi_mode] = (
                current[self.velocity_slice, phi_mode]
                + force_scale * h_phi[:, 3 * previous_step + 1]
            )
            next_coefficients[self.velocity_slice, psi_mode] = (
                current[self.velocity_slice, psi_mode]
                + force_scale * h_psi[:, 3 * previous_step + 2]
            )

        # The current step introduces three independent first-order modes.
        new_force_mode = self._mode_index(step, 0)
        new_phi_mode = self._mode_index(step, 1)
        new_psi_mode = self._mode_index(step, 2)
        next_coefficients[self.velocity_slice, new_force_mode] = (
            self.thrust_noise_std / mean[self.mass_index] * h0 * np.sqrt(dt)
        )
        next_coefficients[7, new_phi_mode] = self.pitch_noise_std * np.sqrt(dt)
        next_coefficients[8, new_psi_mode] = self.yaw_noise_std * np.sqrt(dt)

        next_mean, standard_deviation = self.statistics(next_coefficients)
        return next_coefficients, next_mean, standard_deviation

    @staticmethod
    def statistics(coefficients: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return all nine state means and standard deviations."""
        array = np.asarray(coefficients, dtype=float)
        if array.ndim != 2 or array.shape[0] != Hopper.state_size:
            raise ValueError("coefficients must have shape (9, number_of_basis_terms)")
        mean = array[:, 0].copy()
        standard_deviation = np.sqrt(np.sum(array[:, 1:] ** 2, axis=1))
        return mean, standard_deviation
