"""Deterministic linear Koopman model predictive controller."""

from typing import Callable

import casadi as ca
import numpy as np


Array = np.ndarray


class KoopmanMPC:
    """Condensed deterministic K-MPC with a reusable qpOASES solver."""

    def __init__(
        self,
        n_lift: int,
        delay_dim: int,
        ny: int,
        nu: int,
        horizon: int,
        sample_time: float,
        output_matrix: Array,
        output_weight: Array,
        input_weight: Array,
        terminal_weight: Array,
        state_constraint_matrix: Array,
        state_lower_bound: Array,
        state_upper_bound: Array,
        input_constraint_matrix: Array,
        input_lower_bound: Array,
        input_upper_bound: Array,
        terminal_constraint_matrix: Array,
        terminal_lower_bound: Array,
        terminal_upper_bound: Array,
        output_reference: Callable[[float], Array],
        input_reference: Callable[[float], Array],
        initial_time: float = 0.0,
    ) -> None:
        self.n_lift = n_lift
        self.delay_dim = delay_dim
        self.ny = ny
        self.nu = nu
        self.horizon = horizon
        self.sample_time = sample_time
        self.output_matrix = np.asarray(output_matrix, dtype=float)
        self.output_weight = np.asarray(output_weight, dtype=float)
        self.input_weight = np.asarray(input_weight, dtype=float)
        self.terminal_weight = np.asarray(terminal_weight, dtype=float)
        self.state_constraint_matrix = np.asarray(state_constraint_matrix, dtype=float)
        self.state_lower_bound = np.asarray(state_lower_bound, dtype=float).reshape(-1)
        self.state_upper_bound = np.asarray(state_upper_bound, dtype=float).reshape(-1)
        self.input_constraint_matrix = np.asarray(input_constraint_matrix, dtype=float)
        self.input_lower_bound = np.asarray(input_lower_bound, dtype=float).reshape(-1)
        self.input_upper_bound = np.asarray(input_upper_bound, dtype=float).reshape(-1)
        self.terminal_constraint_matrix = np.asarray(
            terminal_constraint_matrix, dtype=float
        )
        self.terminal_lower_bound = np.asarray(terminal_lower_bound, dtype=float).reshape(-1)
        self.terminal_upper_bound = np.asarray(terminal_upper_bound, dtype=float).reshape(-1)
        self.output_reference = output_reference
        self.input_reference = input_reference
        self.initial_time = initial_time

        self._solver = None
        self._constraint_bounds = None
        self._output_reference_horizon = None
        self._input_reference_horizon = None
        self.control_sequence = None

    def build(self) -> None:
        """Build the parametric QP once for repeated closed-loop solves."""
        nz, nd, ny, nu = self.n_lift, self.delay_dim, self.ny, self.nu
        horizon = self.horizon

        state_matrix = ca.hcat(
            [self.state_constraint_matrix, ca.SX.zeros(self.state_constraint_matrix.shape[0], nz - nd)]
        )
        terminal_matrix = ca.hcat(
            [self.terminal_constraint_matrix, ca.SX.zeros(self.terminal_constraint_matrix.shape[0], nz - nd)]
        )

        controls = ca.SX.sym("controls", horizon * nu)
        initial_state = ca.SX.sym("initial_state", nz)
        output_reference = ca.SX.sym("output_reference", (horizon + 1) * ny)
        input_reference = ca.SX.sym("input_reference", horizon * nu)
        A = ca.SX.sym("A", nz, nz)
        B = ca.SX.sym("B", nz, nu)

        lifted_state = initial_state
        cost = 0
        constraints = []
        lower_bounds = []
        upper_bounds = []

        for stage in range(horizon):
            control = controls[stage * nu : (stage + 1) * nu]
            output_error = (
                self.output_matrix @ lifted_state
                - output_reference[stage * ny : (stage + 1) * ny]
            )
            input_error = control - input_reference[stage * nu : (stage + 1) * nu]
            cost += (
                output_error.T @ self.output_weight @ output_error
                + input_error.T @ self.input_weight @ input_error
            )
            if stage > 0:
                previous_control = controls[(stage - 1) * nu : stage * nu]
                delta_control = control - previous_control
                cost += delta_control.T @ (10.0 * self.input_weight) @ delta_control

            lifted_state = A @ lifted_state + B @ control
            for row in range(state_matrix.shape[0]):
                constraints.append(state_matrix[row, :] @ lifted_state)
                lower_bounds.append(self.state_lower_bound[row])
                upper_bounds.append(self.state_upper_bound[row])
            for row in range(self.input_constraint_matrix.shape[0]):
                constraints.append(self.input_constraint_matrix[row, :] @ control)
                lower_bounds.append(self.input_lower_bound[row])
                upper_bounds.append(self.input_upper_bound[row])

        terminal_error = (
            self.output_matrix @ lifted_state - output_reference[horizon * ny :]
        )
        cost += terminal_error.T @ self.terminal_weight @ terminal_error
        for row in range(terminal_matrix.shape[0]):
            constraints.append(terminal_matrix[row, :] @ lifted_state)
            lower_bounds.append(self.terminal_lower_bound[row])
            upper_bounds.append(self.terminal_upper_bound[row])

        parameters = ca.vertcat(
            initial_state,
            output_reference,
            input_reference,
            ca.vec(A),
            ca.vec(B),
        )
        qp = {
            "x": controls,
            "p": parameters,
            "f": cost,
            "g": ca.vertcat(*constraints),
        }
        self._solver = ca.qpsol(
            "koopman_mpc_solver", "qpoases", qp, {"printLevel": "none"}
        )
        self._constraint_bounds = {
            "lbg": ca.vertcat(*lower_bounds),
            "ubg": ca.vertcat(*upper_bounds),
        }
        self.control_sequence = np.zeros((horizon * nu, 1))
        self.reset()

    def reset(self) -> None:
        """Reset references and the control warm start."""
        output_values = [
            self.output_reference(self.initial_time + stage * self.sample_time)
            for stage in range(self.horizon + 1)
        ]
        input_values = [
            self.input_reference(self.initial_time + stage * self.sample_time)
            for stage in range(self.horizon)
        ]
        self._output_reference_horizon = np.vstack(output_values).reshape(-1, 1)
        self._input_reference_horizon = np.vstack(input_values).reshape(-1, 1)
        self.control_sequence = np.zeros((self.horizon * self.nu, 1))

    def solve(
        self, lifted_state: Array, current_time: float, A: Array, B: Array
    ) -> tuple[Array, float]:
        """Solve one K-MPC step using deterministic EDMD matrices ``A,B``."""
        if self._solver is None or self._constraint_bounds is None:
            raise RuntimeError("build() must be called before solve()")

        output_horizon = self._output_reference_horizon
        input_horizon = self._input_reference_horizon
        parameters = ca.vertcat(
            lifted_state,
            output_horizon,
            input_horizon,
            np.asarray(A).ravel("F"),
            np.asarray(B).ravel("F"),
        )
        warm_start = np.vstack(
            (
                self.control_sequence[self.nu :, :],
                self.control_sequence[-self.nu :, :],
            )
        )
        result = self._solver(
            x0=warm_start,
            p=parameters,
            lbg=self._constraint_bounds["lbg"],
            ubg=self._constraint_bounds["ubg"],
        )
        self.control_sequence = np.asarray(result["x"])

        self._output_reference_horizon = np.vstack(
            (
                output_horizon[self.ny :, :],
                self.output_reference(
                    current_time + (self.horizon + 1) * self.sample_time
                ),
            )
        )
        self._input_reference_horizon = np.vstack(
            (
                input_horizon[self.nu :, :],
                self.input_reference(current_time + self.horizon * self.sample_time),
            )
        )
        return self.control_sequence.copy(), float(result["f"])
