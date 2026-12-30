"""Direct first-order PCE nonlinear MPC for the baseline comparison."""

from __future__ import annotations

import time

import casadi as ca
import numpy as np

from pce_koopman_mpc.controller_protocol import ControllerOutput
from pce_koopman_mpc.hopper import Hopper


ATTITUDE_CHANCE_LOWER_BOUND = np.array([np.pi / 6.0, -np.pi / 3.0])
ATTITUDE_CHANCE_UPPER_BOUND = np.array([5.0 * np.pi / 6.0, np.pi / 3.0])


class PceNmpcSolveError(RuntimeError):
    """Raised when the PCE-NMPC NLP cannot produce a valid solution."""


class PceNmpcController:
    """Single-shooting PCE-NMPC using the direct Hermite coefficient recursion."""

    algorithm_name = "pce_nmpc"

    def __init__(
        self,
        plant: Hopper,
        *,
        horizon: int = 40,
        kappa: float = 1.96,
        position_tolerance_m: float = 2.0,
        solver_tolerance: float = 1.0e-6,
        max_iterations: int = 500,
        acceptable_tolerance: float = 1.0e-5,
        acceptable_iterations: int = 3,
        warm_start_multipliers: bool = True,
        hessian_approximation: str = "exact",
    ) -> None:
        self.plant = plant
        self.horizon = int(horizon)
        self.kappa = float(kappa)
        self.position_tolerance_m = float(position_tolerance_m)
        self.warm_start_multipliers = bool(warm_start_multipliers)
        if hessian_approximation not in {"exact", "limited-memory"}:
            raise ValueError(
                "hessian_approximation must be 'exact' or 'limited-memory'"
            )
        self.hessian_approximation = hessian_approximation
        self.dt = float(plant.sample_time)
        if self.horizon < 1:
            raise ValueError("horizon must be positive")
        if self.horizon > plant.n_steps:
            raise ValueError("horizon cannot exceed the plant coefficient horizon")

        self.n_coefficients = 1 + 3 * self.horizon
        self._control_lower = np.array(
            [
                100.0 + self.kappa * plant.thrust_noise_std / np.sqrt(self.dt),
                np.pi / 6.0,
                -np.pi / 3.0,
            ]
        )
        self._control_upper = np.array(
            [
                4000.0 - self.kappa * plant.thrust_noise_std / np.sqrt(self.dt),
                5.0 * np.pi / 6.0,
                np.pi / 3.0,
            ]
        )
        if np.any(self._control_lower >= self._control_upper):
            raise ValueError("PCE-NMPC input bounds are inconsistent")

        (
            self._solver,
            self._prediction_function,
            self._constraint_lower,
            self._constraint_upper,
        ) = self._build_problem(
            solver_tolerance=solver_tolerance,
            max_iterations=max_iterations,
            acceptable_tolerance=acceptable_tolerance,
            acceptable_iterations=acceptable_iterations,
            hessian_approximation=hessian_approximation,
        )
        self._warm_start = np.tile(
            [plant.initial_mass * plant.lunar_gravity, np.pi / 2.0, 0.0],
            (self.horizon, 1),
        )
        self._warm_lam_x: np.ndarray | None = None
        self._warm_lam_g: np.ndarray | None = None

    @property
    def control_lower_bound(self) -> np.ndarray:
        return self._control_lower.copy()

    @property
    def control_upper_bound(self) -> np.ndarray:
        return self._control_upper.copy()

    def reset(self, initial_measurement: np.ndarray, previous_control: np.ndarray) -> None:
        measurement = np.asarray(initial_measurement, dtype=float).reshape(-1)
        previous = np.asarray(previous_control, dtype=float).reshape(3)
        if measurement.shape != (9,):
            raise ValueError("initial_measurement must have shape (9,)")
        if not np.all(np.isfinite(previous)):
            raise ValueError("previous_control must be finite")
        self._warm_start = np.tile(previous, (self.horizon, 1))
        self._warm_lam_x = None
        self._warm_lam_g = None

    def solve(
        self, measurement: np.ndarray, previous_control: np.ndarray
    ) -> ControllerOutput:
        state = np.asarray(measurement, dtype=float).reshape(-1)
        previous = np.asarray(previous_control, dtype=float).reshape(3)
        if state.shape != (9,) or not np.all(np.isfinite(state)):
            raise ValueError("measurement must be a finite 9-D state")
        if previous.shape != (3,) or not np.all(np.isfinite(previous)):
            raise ValueError("previous_control must be a finite 3-D input")

        warm = np.vstack((self._warm_start[1:], self._warm_start[-1:]))
        started = time.perf_counter()
        try:
            solver_arguments = dict(
                x0=warm.reshape(-1),
                p=np.concatenate((state, previous)),
                lbx=np.tile(self._control_lower, self.horizon),
                ubx=np.tile(self._control_upper, self.horizon),
                lbg=self._constraint_lower,
                ubg=self._constraint_upper,
            )
            if self.warm_start_multipliers and self._warm_lam_x is not None:
                solver_arguments["lam_x0"] = self._shift_lam_x(self._warm_lam_x)
                solver_arguments["lam_g0"] = self._shift_lam_g(self._warm_lam_g)
            result = self._solver(**solver_arguments)
            stats = self._solver.stats()
            if not bool(stats.get("success", False)):
                raise PceNmpcSolveError(
                    f"IPOPT failed: {stats.get('return_status', 'unknown status')}"
                )
            flat_solution = np.asarray(result["x"], dtype=float).reshape(-1)
            sequence = flat_solution.reshape(self.horizon, 3)
            if not np.all(np.isfinite(sequence)):
                raise PceNmpcSolveError("IPOPT returned nonfinite controls")
            objective = float(result["f"])
        except (PceNmpcSolveError, RuntimeError, ValueError) as error:
            elapsed = time.perf_counter() - started
            return ControllerOutput(
                control=np.full(3, np.nan),
                control_sequence=np.empty((3, 0)),
                solver_status="failed",
                objective=np.nan,
                solve_time_s=elapsed,
                failure_reason=str(error),
            )

        elapsed = time.perf_counter() - started
        self._warm_start = sequence.copy()
        if self.warm_start_multipliers:
            self._warm_lam_x = np.asarray(result["lam_x"], dtype=float).reshape(-1)
            self._warm_lam_g = np.asarray(result["lam_g"], dtype=float).reshape(-1)
        means, standard_deviations, risk_margins, terminal_attitude_error = (
            self._prediction_function(
                np.concatenate((state, previous)), sequence.reshape(-1)
            )
        )
        means = np.asarray(means, dtype=float).reshape(self.horizon, 9)
        standard_deviations = np.asarray(standard_deviations, dtype=float).reshape(
            self.horizon, 9
        )
        risk_margins = np.asarray(risk_margins, dtype=float).reshape(self.horizon)
        terminal_attitude_error = np.asarray(
            terminal_attitude_error, dtype=float
        ).reshape(2)
        attitude_mean = means[:, 7:9]
        attitude_standard_deviation = standard_deviations[:, 7:9]
        attitude_lower_margins = (
            attitude_mean
            - self.kappa * attitude_standard_deviation
            - ATTITUDE_CHANCE_LOWER_BOUND[None, :]
        )
        attitude_upper_margins = (
            ATTITUDE_CHANCE_UPPER_BOUND[None, :]
            - attitude_mean
            - self.kappa * attitude_standard_deviation
        )
        attitude_constraints_satisfied = bool(
            np.all(attitude_lower_margins >= 0.0)
            and np.all(attitude_upper_margins >= 0.0)
        )
        iteration_count = int(stats.get("iter_count", -1))
        return ControllerOutput(
            control=sequence[0].copy(),
            control_sequence=sequence.T.copy(),
            solver_status="success",
            objective=objective,
            solve_time_s=elapsed,
            predicted_mean=means,
            predicted_standard_deviation=standard_deviations,
            minimum_height_risk_margin_m=float(np.min(risk_margins)),
            diagnostics={
                "height_risk_margins": risk_margins,
                "attitude_lower_margins": attitude_lower_margins,
                "attitude_upper_margins": attitude_upper_margins,
                "maximum_predicted_attitude_standard_deviation": np.max(
                    attitude_standard_deviation, axis=0
                ),
                "attitude_chance_constraints_satisfied": attitude_constraints_satisfied,
                "terminal_attitude_error": terminal_attitude_error,
                "input_bounds": (self.control_lower_bound, self.control_upper_bound),
                "iteration_count": iteration_count,
            },
        )

    def _shift_lam_x(self, multipliers: np.ndarray) -> np.ndarray:
        values = np.asarray(multipliers, dtype=float).reshape(self.horizon, 3)
        return np.vstack((values[1:], values[-1:])).reshape(-1)

    def _shift_lam_g(self, multipliers: np.ndarray) -> np.ndarray:
        values = np.asarray(multipliers, dtype=float).reshape(-1)
        path_size = 5 * self.horizon
        path = values[:path_size].reshape(self.horizon, 5)
        terminal = values[path_size:]
        return np.concatenate(
            (np.vstack((path[1:], path[-1:])).reshape(-1), terminal)
        )

    def _build_problem(
        self,
        *,
        solver_tolerance: float,
        max_iterations: int,
        acceptable_tolerance: float,
        acceptable_iterations: int,
        hessian_approximation: str,
    ):
        state_parameter = ca.SX.sym("state_parameter", 12)
        controls = ca.SX.sym("controls", 3, self.horizon)
        coefficients = ca.SX.zeros(9, self.n_coefficients)
        for state_index in range(9):
            coefficients[state_index, 0] = state_parameter[state_index]

        coefficient_history = []
        means = []
        standard_deviations = []
        risk_margins = []
        objective = 0
        phi_variance = ca.SX(0.0)
        psi_variance = ca.SX(0.0)

        q_x = 50.0 / (1000.0**2)
        q_v = 1.0 / (50.0**2)
        q_x_terminal = 100.0 / (1000.0**2)
        q_v_terminal = 10.0 / (50.0**2)
        q_theta = 0.01
        q_theta_terminal = 5.0
        theta_reference = ca.SX([np.pi / 2.0, 0.0])
        q_u = ca.diag(ca.SX([0.01 / (2000.0**2), 0.01, 0.01]))
        q_du = ca.diag(ca.SX([0.1 / (2000.0**2), 0.1, 0.1]))
        input_reference = ca.SX([0.0, np.pi / 2.0, 0.0])

        for step in range(self.horizon):
            # Match PK-MPC: stage state costs use x_0, ..., x_{N-1}.
            stage_mean = coefficients[:, 0]
            position_error = stage_mean[0:3]
            velocity_error = stage_mean[3:6]
            attitude_error = stage_mean[7:9] - theta_reference
            input_error = controls[:, step] - input_reference
            previous_input = (
                state_parameter[9:12] if step == 0 else controls[:, step - 1]
            )
            delta_input = controls[:, step] - previous_input
            objective += q_x * ca.sumsqr(position_error)
            objective += q_v * ca.sumsqr(velocity_error)
            objective += q_theta * ca.sumsqr(attitude_error)
            objective += ca.mtimes([input_error.T, q_u, input_error])
            objective += ca.mtimes([delta_input.T, q_du, delta_input])

            coefficients = self._symbolic_pce_step(
                coefficients,
                controls[:, step],
                step,
                phi_variance,
                psi_variance,
            )
            attitude_factor = 1.0 - self.dt / self.plant.attitude_time_constant
            phi_variance = (
                attitude_factor**2 * phi_variance
                + (self.plant.pitch_noise_std**2) * self.dt
            )
            psi_variance = (
                attitude_factor**2 * psi_variance
                + (self.plant.yaw_noise_std**2) * self.dt
            )
            coefficient_history.append(coefficients)
            mean = coefficients[:, 0]
            std = ca.SX.zeros(9, 1)
            for state_index in range(9):
                std[state_index] = ca.sqrt(
                    ca.sumsqr(coefficients[state_index, 1:])
                )
            means.append(mean)
            standard_deviations.append(std)
            risk_margin = mean[1] - self.kappa * std[1]
            risk_margins.append(risk_margin)

        terminal_mean = means[-1]
        objective += q_x_terminal * ca.sumsqr(terminal_mean[0:3])
        objective += q_v_terminal * ca.sumsqr(terminal_mean[3:6])
        terminal_attitude_error = terminal_mean[7:9] - theta_reference
        objective += q_theta_terminal * ca.sumsqr(terminal_attitude_error)

        constraints = []
        lower_bounds = []
        upper_bounds = []
        for step, mean in enumerate(means):
            std = standard_deviations[step]
            constraints.extend(
                [
                    mean[1] - self.kappa * std[1],
                    mean[7] - self.kappa * std[7],
                    mean[7] + self.kappa * std[7],
                    mean[8] - self.kappa * std[8],
                    mean[8] + self.kappa * std[8],
                ]
            )
            lower_bounds.extend(
                [
                    0.0,
                    ATTITUDE_CHANCE_LOWER_BOUND[0],
                    -np.inf,
                    ATTITUDE_CHANCE_LOWER_BOUND[1],
                    -np.inf,
                ]
            )
            upper_bounds.extend(
                [
                    np.inf,
                    np.inf,
                    ATTITUDE_CHANCE_UPPER_BOUND[0],
                    np.inf,
                    ATTITUDE_CHANCE_UPPER_BOUND[1],
                ]
            )
        nlp = {
            "x": ca.reshape(controls, -1, 1),
            "p": state_parameter,
            "f": objective,
            "g": ca.vertcat(*constraints),
        }
        options = {
            "ipopt.print_level": 0,
            "print_time": False,
            "ipopt.tol": float(solver_tolerance),
            "ipopt.max_iter": int(max_iterations),
            "ipopt.acceptable_tol": float(acceptable_tolerance),
            "ipopt.acceptable_iter": int(acceptable_iterations),
            "ipopt.hessian_approximation": hessian_approximation,
            "ipopt.mu_strategy": "adaptive",
            "ipopt.warm_start_init_point": "yes",
            "ipopt.warm_start_bound_push": 1.0e-6,
            "ipopt.warm_start_mult_bound_push": 1.0e-6,
            "ipopt.sb": "yes",
        }
        solver = ca.nlpsol("pce_nmpc_solver", "ipopt", nlp, options)

        mean_output = ca.vertcat(*means)
        std_output = ca.vertcat(*standard_deviations)
        risk_output = ca.vertcat(*risk_margins)
        terminal_output = ca.vertcat(
            terminal_attitude_error[0], terminal_attitude_error[1]
        )
        prediction_function = ca.Function(
            "pce_nmpc_prediction",
            [state_parameter, ca.reshape(controls, -1, 1)],
            [mean_output, std_output, risk_output, terminal_output],
        )
        return (
            solver,
            prediction_function,
            np.asarray(lower_bounds, dtype=float),
            np.asarray(upper_bounds, dtype=float),
        )

    def _symbolic_pce_step(
        self, current, control, step: int, phi_variance, psi_variance
    ):
        """CasADi translation of ``hopper_pce.HopperPCE.dynamics``."""
        next_coefficients = ca.SX(current)
        mean = current[:, 0]
        force_com, phi_com, psi_com = control[0], control[1], control[2]
        dt = self.dt
        phi_mean, psi_mean = mean[7], mean[8]
        rho = ca.exp(-0.5 * (phi_variance + psi_variance))
        rho_psi = ca.exp(-0.5 * psi_variance)
        h0 = ca.vertcat(
            rho * ca.cos(phi_mean) * ca.cos(psi_mean),
            rho * ca.sin(phi_mean) * ca.cos(psi_mean),
            -rho_psi * ca.sin(psi_mean),
        )

        next_coefficients[0:3, 0] = mean[0:3] + mean[3:6] * dt
        next_coefficients[3:6, 0] = mean[3:6] + (
            force_com / mean[6] * h0 - ca.vertcat(0.0, self.plant.lunar_gravity, 0.0)
        ) * dt
        next_coefficients[6, 0] = mean[6] - force_com / (
            self.plant.specific_impulse * self.plant.earth_gravity
        ) * dt
        attitude_factor = 1.0 - dt / self.plant.attitude_time_constant
        next_coefficients[7, 0] = attitude_factor * phi_mean + (1.0 - attitude_factor) * phi_com
        next_coefficients[8, 0] = attitude_factor * psi_mean + (1.0 - attitude_factor) * psi_com

        for mode in range(1, 1 + 3 * step):
            next_coefficients[0:3, mode] = (
                current[0:3, mode] + current[3:6, mode] * dt
            )

        for previous_step in range(step):
            phi_mode = 1 + 3 * previous_step + 1
            psi_mode = 1 + 3 * previous_step + 2
            phi_coefficient = current[7, phi_mode]
            psi_coefficient = current[8, psi_mode]
            h_phi = phi_coefficient * rho * ca.vertcat(
                -ca.sin(phi_mean) * ca.cos(psi_mean),
                ca.cos(phi_mean) * ca.cos(psi_mean),
                0.0,
            )
            h_psi = psi_coefficient * ca.vertcat(
                -rho * ca.cos(phi_mean) * ca.sin(psi_mean),
                -rho * ca.sin(phi_mean) * ca.sin(psi_mean),
                -rho_psi * ca.cos(psi_mean),
            )
            force_scale = force_com / mean[6] * dt
            next_coefficients[7, phi_mode] = attitude_factor * current[7, phi_mode]
            next_coefficients[8, psi_mode] = attitude_factor * current[8, psi_mode]
            next_coefficients[3:6, phi_mode] = current[3:6, phi_mode] + force_scale * h_phi
            next_coefficients[3:6, psi_mode] = current[3:6, psi_mode] + force_scale * h_psi

        new_force_mode = 1 + 3 * step
        new_phi_mode = new_force_mode + 1
        new_psi_mode = new_force_mode + 2
        next_coefficients[3:6, new_force_mode] = (
            self.plant.thrust_noise_std / mean[6] * h0 * np.sqrt(dt)
        )
        next_coefficients[7, new_phi_mode] = self.plant.pitch_noise_std * np.sqrt(dt)
        next_coefficients[8, new_psi_mode] = self.plant.yaw_noise_std * np.sqrt(dt)
        return next_coefficients
