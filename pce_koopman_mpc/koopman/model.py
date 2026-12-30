"""Deterministic EDMD model with RBF observables and delay embedding."""

from dataclasses import dataclass
import time
from collections.abc import Sequence
from typing import Callable

import numpy as np
from scipy.linalg import pinv


Array = np.ndarray


@dataclass(frozen=True)
class EDMDResult:
    """Matrices learned by EDMD for ``z[k+1] = A z[k] + B u[k]``."""

    A: Array
    B: Array
    C: Array
    relative_residual: float


@dataclass(frozen=True)
class BilinearEDMDResult:
    """Matrices for ``z+ = A z + B u + sum_j H[j] z_bar u[j]``.

    ``H[j]`` corresponds to the ``j``-th input coordinate.  The interaction
    state ``z_bar`` is the lifted state without its final constant observable.
    """

    A: Array
    H: tuple[Array, ...]
    B: Array
    C: Array
    relative_residual: float


class KoopmanModel:
    """RBF lifting, delay embedding, data generation, and EDMD regression.

    Dataset variables are stored by rows and samples by columns. For delay
    order ``nd``, the delay state is ordered as
    ``[y_k; u_{k-1}; y_{k-1}; ...; u_{k-nd}; y_{k-nd}]``.
    """

    def __init__(
        self,
        nx: int,
        ny: int,
        nu: int,
        n_rbf: int,
        rbf_type: str,
        state_range: tuple[float, float],
        input_range: tuple[float, float],
        nd: int = 0,
        random_seed: int = 42,
        physical_state_range: tuple[Array, Array] | None = None,
        physical_input_range: tuple[Array, Array] | None = None,
        state_passthrough_indices: Sequence[int] = (),
        input_passthrough_indices: Sequence[int] = (),
        lift_fun: Callable[["KoopmanModel", Array], Array] | None = None,
        n_lift: int | None = None,
    ) -> None:
        self.nx = nx
        self.ny = ny
        self.nu = nu
        self.nd = nd
        self.delay_dim = (nd + 1) * ny + nd * nu
        self.rbf_type = rbf_type.lower()
        self.state_range = state_range
        self.input_range = input_range
        self._physical_state_range = self._validate_physical_range(
            physical_state_range, nx, "physical_state_range"
        )
        self._physical_input_range = self._validate_physical_range(
            physical_input_range, nu, "physical_input_range"
        )
        self._state_passthrough_indices = self._validate_indices(
            state_passthrough_indices, nx, "state_passthrough_indices"
        )
        self._input_passthrough_indices = self._validate_indices(
            input_passthrough_indices, nu, "input_passthrough_indices"
        )
        if self.nd != 0 and self._state_passthrough_indices.size:
            raise ValueError("state passthrough coordinates require nd=0")
        self._state_coordinate_range = self._coordinate_range(
            nx,
            state_range,
            self._physical_state_range,
            self._state_passthrough_indices,
        )
        self._input_coordinate_range = self._coordinate_range(
            nu,
            input_range,
            self._physical_input_range,
            self._input_passthrough_indices,
        )
        if nd == 0 and self.delay_dim == nx:
            delay_coordinate_range = self._state_coordinate_range
        else:
            delay_coordinate_range = (
                np.full((self.delay_dim, 1), state_range[0], dtype=float),
                np.full((self.delay_dim, 1), state_range[1], dtype=float),
            )

        # RandomState preserves the original experiment's seeded rand sequence
        # without mutating NumPy's process-global random state.
        self._rng = np.random.RandomState(random_seed)
        self.n_rbf = int(n_rbf)
        if self.n_rbf < 0:
            raise ValueError("n_rbf must be nonnegative")
        self.lift_fun = lift_fun
        if lift_fun is None:
            center_lower, center_upper = delay_coordinate_range
            self.centers = (
                (center_upper - center_lower)
                * self._rng.rand(self.delay_dim, self.n_rbf)
                + center_lower
            )
            expected_n_lift = self.delay_dim + self.n_rbf
            if n_lift is not None and int(n_lift) != expected_n_lift:
                raise ValueError(
                    "default lift requires n_lift = delay_dim + n_rbf"
                )
            self.n_lift = expected_n_lift
        else:
            if n_lift is None or int(n_lift) < self.delay_dim:
                raise ValueError("custom lift_fun requires a valid n_lift")
            self.centers = None
            self.n_lift = int(n_lift)

    def lift(self, delay_state: Array) -> Array:
        """Lift one or more delay-state columns into the EDMD coordinates."""
        delay_state = np.asarray(delay_state, dtype=float)
        if delay_state.ndim == 1:
            delay_state = delay_state[:, None]
        if delay_state.shape[0] != self.delay_dim:
            raise ValueError(
                f"delay_state must have {self.delay_dim} rows, "
                f"got {delay_state.shape[0]}"
            )
        if self.lift_fun is None:
            return np.vstack((delay_state, self.rbf(delay_state, self.centers)))
        lifted = np.asarray(self.lift_fun(self, delay_state), dtype=float)
        expected = (self.n_lift, delay_state.shape[1])
        if lifted.shape != expected:
            raise ValueError(
                f"lift_fun must return shape {expected}, got {lifted.shape}"
            )
        return lifted

    def rbf(self, values: Array, centers: Array) -> Array:
        """Evaluate the configured RBF type at caller-supplied centers."""
        values = np.asarray(values, dtype=float)
        centers = np.asarray(centers, dtype=float)
        if values.ndim != 2 or centers.ndim != 2:
            raise ValueError("RBF values and centers must both be two-dimensional")
        if values.shape[0] != centers.shape[0]:
            raise ValueError("RBF values and centers must have matching row counts")
        result = np.zeros((centers.shape[1], values.shape[1]))
        for center_index in range(centers.shape[1]):
            difference = values - centers[:, center_index : center_index + 1]
            radius_squared = np.sum(difference**2, axis=0)

            if self.rbf_type == "thinplate":
                with np.errstate(divide="ignore", invalid="ignore"):
                    basis = radius_squared * np.log(np.sqrt(radius_squared))
                basis[~np.isfinite(basis)] = 0.0
            elif self.rbf_type == "gauss":
                basis = np.exp(-radius_squared)
            elif self.rbf_type == "invquad":
                basis = 1.0 / (1.0 + radius_squared)
            elif self.rbf_type == "invmultquad":
                basis = 1.0 / np.sqrt(1.0 + radius_squared)
            elif self.rbf_type == "polyharmonic":
                with np.errstate(divide="ignore", invalid="ignore"):
                    basis = np.sqrt(radius_squared) * np.log(
                        np.sqrt(radius_squared)
                    )
                basis[~np.isfinite(basis)] = 0.0
            else:
                raise ValueError(f"unsupported RBF type: {self.rbf_type}")
            result[center_index, :] = basis
        return result

    def normalize_state(self, physical_state: Array) -> Array:
        """Map physical state columns to ``state_range`` coordinates."""
        normalized = self._normalize(
            physical_state,
            self._physical_state_range,
            self.state_range,
            self.nx,
            "state",
        )
        return self._preserve_coordinates(
            physical_state,
            normalized,
            self._state_passthrough_indices,
            self.nx,
            "state",
        )

    def denormalize_state(self, normalized_state: Array) -> Array:
        """Map state columns from ``state_range`` to physical coordinates."""
        physical = self._denormalize(
            normalized_state,
            self._physical_state_range,
            self.state_range,
            self.nx,
            "state",
        )
        return self._preserve_coordinates(
            normalized_state,
            physical,
            self._state_passthrough_indices,
            self.nx,
            "state",
        )

    def normalize_input(self, physical_input: Array) -> Array:
        """Map physical input columns to ``input_range`` coordinates."""
        normalized = self._normalize(
            physical_input,
            self._physical_input_range,
            self.input_range,
            self.nu,
            "input",
        )
        return self._preserve_coordinates(
            physical_input,
            normalized,
            self._input_passthrough_indices,
            self.nu,
            "input",
        )

    def denormalize_input(self, normalized_input: Array) -> Array:
        """Map input columns from ``input_range`` to physical coordinates."""
        physical = self._denormalize(
            normalized_input,
            self._physical_input_range,
            self.input_range,
            self.nu,
            "input",
        )
        return self._preserve_coordinates(
            normalized_input,
            physical,
            self._input_passthrough_indices,
            self.nu,
            "input",
        )

    def update_delay_state(
        self, delay_state: Array, next_output: Array, current_input: Array
    ) -> tuple[Array, bool]:
        """Append one transition while preserving the repository delay order."""
        if self.nd == 0:
            return next_output, True

        incomplete_rows = self.ny * self.nd + (self.nd - 1) * self.nu
        if delay_state.shape[0] <= incomplete_rows:
            return np.vstack((next_output, current_input, delay_state)), False
        return (
            np.vstack((next_output, current_input, delay_state[: -self.ny - self.nu, :])),
            True,
        )

    def initialize_delay_state(
        self, x0: Array, dynamics: Callable[[Array, Array], Array], output_matrix: Array
    ) -> tuple[Array, Array]:
        """Pre-roll the plant by ``nd`` steps to form a complete delay state."""
        x_true = np.asarray(x0, dtype=float).copy()
        delay_state = output_matrix @ x_true
        input_min, input_max = self._input_coordinate_range

        for _ in range(self.nd):
            shape = (self.nu, delay_state.shape[1])
            random_input = 0.5 * (
                (input_max - input_min) * self._rng.rand(*shape) + input_min
            )
            x_true = dynamics(x_true, random_input)
            next_output = output_matrix @ x_true
            delay_state, _ = self.update_delay_state(
                delay_state, next_output, random_input
            )
        return delay_state, x_true

    def generate_data(
        self,
        dynamics: Callable[[Array, Array], Array],
        output_matrix: Array,
        n_steps: int,
        n_trajectories: int,
        initial_state: Array | None = None,
        dynamics_in_physical_coordinates: bool = False,
    ) -> tuple[Array, Array, Array]:
        """Generate normalized, column-major transition data.

        When ``dynamics_in_physical_coordinates`` is true, sampled normalized
        states and inputs are converted before each dynamics call and the
        returned physical state is normalized before being stored.
        """
        if dynamics_in_physical_coordinates and self.nd != 0:
            raise ValueError("physical-coordinate data generation requires nd=0")
        state_min, state_max = self._state_coordinate_range
        input_min, input_max = self._input_coordinate_range
        inputs = (
            (input_max - input_min)
            * self._rng.rand(self.nu, n_steps * n_trajectories)
            + input_min
        )

        if initial_state is None:
            current_state = (
                (state_max - state_min) * self._rng.rand(self.nx, n_trajectories)
                + state_min
            )
        else:
            current_state = np.asarray(initial_state, dtype=float)
            expected = (self.nx, n_trajectories)
            if current_state.shape != expected:
                raise ValueError(f"initial_state must have shape {expected}")

        started = time.perf_counter()
        if self.nd == 0:
            current_data = current_state.copy()
            next_state = self._call_dynamics(
                dynamics,
                current_state,
                inputs[:, :n_trajectories],
                dynamics_in_physical_coordinates,
            )
            self._require_finite(next_state, "generated state")
            next_data = next_state.copy()
            current_state = next_state
            for index in range(1, n_steps):
                next_state = self._call_dynamics(
                    dynamics,
                    current_state,
                    inputs[:, index * n_trajectories : (index + 1) * n_trajectories],
                    dynamics_in_physical_coordinates,
                )
                self._require_finite(next_state, "generated state")
                current_data = np.hstack((current_data, current_state))
                next_data = np.hstack((next_data, next_state))
                current_state = next_state
        else:
            current_data = np.empty((self.delay_dim, 0))
            next_data = np.empty((self.delay_dim, 0))
            delay_state = output_matrix @ current_state
            for index in range(n_steps):
                current_input = inputs[
                    :, index * n_trajectories : (index + 1) * n_trajectories
                ]
                next_state = dynamics(current_state, current_input)
                self._require_finite(next_state, "generated state")
                next_output = output_matrix @ next_state
                delay_next, full = self.update_delay_state(
                    delay_state, next_output, current_input
                )
                if full:
                    current_data = np.hstack((current_data, delay_state))
                    next_data = np.hstack((next_data, delay_next))
                delay_state = delay_next
                current_state = next_state

        print(f"Data generation DONE, time = {time.perf_counter() - started:.2f} s")
        return current_data, next_data, inputs[:, -current_data.shape[1] :]

    def predict(
        self,
        learned_model: EDMDResult,
        current: Array,
        inputs: Array,
    ) -> Array:
        """Predict the next normalized delay state from normalized columns."""
        current_columns, squeeze = self._as_columns(
            current, self.delay_dim, "current"
        )
        input_columns, _ = self._as_columns(inputs, self.nu, "inputs")
        if input_columns.shape[1] == 1 and current_columns.shape[1] != 1:
            input_columns = np.broadcast_to(
                input_columns, (self.nu, current_columns.shape[1])
            )
        if input_columns.shape[1] != current_columns.shape[1]:
            raise ValueError("inputs must have one column or match current")
        next_lifted = (
            learned_model.A @ self.lift(current_columns)
            + learned_model.B @ input_columns
        )
        prediction = next_lifted[: self.delay_dim, :]
        return prediction[:, 0] if squeeze else prediction

    def predict_physical(
        self,
        learned_model: EDMDResult,
        physical_state: Array,
        physical_input: Array,
    ) -> Array:
        """Predict one physical state step through normalize/predict/restore."""
        if self.nd != 0 or self.nx != self.delay_dim:
            raise ValueError("physical prediction requires a full-state nd=0 model")
        normalized_state = self.normalize_state(physical_state)
        normalized_input = self.normalize_input(physical_input)
        normalized_prediction = self.predict(
            learned_model, normalized_state, normalized_input
        )
        return self.denormalize_state(normalized_prediction)

    def predict_bilinear(
        self,
        learned_model: BilinearEDMDResult,
        current: Array,
        inputs: Array,
    ) -> Array:
        """Predict one model-coordinate step with the bilinear EDMD model."""
        current_columns, squeeze = self._as_columns(
            current, self.delay_dim, "current"
        )
        current_lifted = self.lift(current_columns)
        self._bilinear_interaction_state(current_lifted)
        next_lifted = self.predict_bilinear_lifted(
            learned_model, current_lifted, inputs
        )
        prediction = learned_model.C @ next_lifted
        return prediction[:, 0] if squeeze else prediction

    def predict_bilinear_lifted(
        self,
        learned_model: BilinearEDMDResult,
        current_lifted: Array,
        inputs: Array,
    ) -> Array:
        """Advance supplied lifted coordinates without lifting them again.

        Predicted lifted coordinates are accepted as-is, including the final
        coordinate. This supports recursive lifted-state rollout without
        projecting each prediction back onto the lifting manifold.
        """
        self._validate_bilinear_result(learned_model)
        lifted_columns, squeeze = self._as_columns(
            current_lifted, self.n_lift, "current_lifted"
        )
        input_columns, _ = self._as_columns(inputs, self.nu, "inputs")
        if input_columns.shape[1] == 1 and lifted_columns.shape[1] != 1:
            input_columns = np.broadcast_to(
                input_columns, (self.nu, lifted_columns.shape[1])
            )
        if input_columns.shape[1] != lifted_columns.shape[1]:
            raise ValueError("inputs must have one column or match current_lifted")

        interaction_state = lifted_columns[:-1, :]
        next_lifted = (
            learned_model.A @ lifted_columns
            + learned_model.B @ input_columns
        )
        for input_index, interaction_matrix in enumerate(learned_model.H):
            interaction = (
                interaction_state * input_columns[input_index : input_index + 1, :]
            )
            next_lifted += interaction_matrix @ interaction

        return next_lifted[:, 0] if squeeze else next_lifted

    def predict_bilinear_physical(
        self,
        learned_model: BilinearEDMDResult,
        physical_state: Array,
        physical_input: Array,
    ) -> Array:
        """Normalize, predict once with the bilinear model, and restore."""
        if self.nd != 0 or self.nx != self.delay_dim:
            raise ValueError("physical prediction requires a full-state nd=0 model")
        normalized_state = self.normalize_state(physical_state)
        normalized_input = self.normalize_input(physical_input)
        normalized_prediction = self.predict_bilinear(
            learned_model, normalized_state, normalized_input
        )
        return self.denormalize_state(normalized_prediction)

    def fit(self, current: Array, following: Array, inputs: Array) -> EDMDResult:
        """Fit the deterministic lifted linear predictor by EDMD."""
        started = time.perf_counter()
        current_lifted = self.lift(current)
        following_lifted = self.lift(following)

        regressand = np.vstack((following_lifted, current))
        regressor = np.vstack((current_lifted, inputs))
        matrix = (regressand @ regressor.T) @ pinv(regressor @ regressor.T)
        A = matrix[: self.n_lift, : self.n_lift]
        B = matrix[: self.n_lift, self.n_lift :]
        C = matrix[self.n_lift :, : self.n_lift]

        residual = following_lifted - A @ current_lifted - B @ inputs
        relative_residual = float(
            np.linalg.norm(residual, ord="fro")
            / np.linalg.norm(following_lifted, ord="fro")
        )
        print(
            f"EDMD regression DONE, time = {time.perf_counter() - started:.2f} s, "
            f"relative residual = {relative_residual:.6f}"
        )
        return EDMDResult(A=A, B=B, C=C, relative_residual=relative_residual)

    def fit_bilinear(
        self,
        current: Array,
        following: Array,
        inputs: Array,
    ) -> BilinearEDMDResult:
        """Fit the documented discrete bilinear predictor by EDMD.

        The sufficient statistics are accumulated in sample chunks so the
        complete 624-by-L hopper regressor does not need to be materialized.
        This is algebraically equivalent to the documented normal-equation
        form ``Z_plus @ Omega.T @ pinv(Omega @ Omega.T)``.
        """
        started = time.perf_counter()
        current_columns, _ = self._as_columns(
            current, self.delay_dim, "current"
        )
        following_columns, _ = self._as_columns(
            following, self.delay_dim, "following"
        )
        input_columns, _ = self._as_columns(inputs, self.nu, "inputs")
        sample_count = current_columns.shape[1]
        if sample_count < 1:
            raise ValueError("bilinear fitting requires at least one sample")
        if following_columns.shape[1] != sample_count:
            raise ValueError("following must have the same sample count as current")
        if input_columns.shape[1] != sample_count:
            raise ValueError("inputs must have the same sample count as current")

        interaction_dim = self.n_lift - 1
        regressor_dim = self.n_lift + self.nu * interaction_dim + self.nu
        gram = np.zeros((regressor_dim, regressor_dim), dtype=float)
        cross = np.zeros((self.n_lift, regressor_dim), dtype=float)
        output_energy = 0.0
        chunk_size = min(8192, sample_count)

        for start in range(0, sample_count, chunk_size):
            block = slice(start, min(start + chunk_size, sample_count))
            current_lifted = self.lift(current_columns[:, block])
            following_lifted = self.lift(following_columns[:, block])
            regressor = self._bilinear_regressor(
                current_lifted, input_columns[:, block]
            )
            gram += regressor @ regressor.T
            cross += following_lifted @ regressor.T
            output_energy += float(np.sum(following_lifted * following_lifted))

        matrix = cross @ pinv(gram)
        A = matrix[:, : self.n_lift]
        offset = self.n_lift
        interaction_matrices = []
        for _ in range(self.nu):
            next_offset = offset + interaction_dim
            interaction_matrices.append(matrix[:, offset:next_offset])
            offset = next_offset
        B = matrix[:, offset : offset + self.nu]
        C = np.hstack(
            (
                np.eye(self.delay_dim),
                np.zeros((self.delay_dim, self.n_lift - self.delay_dim)),
            )
        )

        residual_energy = (
            output_energy
            - 2.0 * float(np.sum(matrix * cross))
            + float(np.sum((matrix @ gram) * matrix))
        )
        residual_energy = max(residual_energy, 0.0)
        relative_residual = float(np.sqrt(residual_energy / output_energy))
        print(
            "Bilinear EDMD regression DONE, "
            f"time = {time.perf_counter() - started:.2f} s, "
            f"relative residual = {relative_residual:.6f}"
        )
        return BilinearEDMDResult(
            A=A,
            H=tuple(interaction_matrices),
            B=B,
            C=C,
            relative_residual=relative_residual,
        )

    def _call_dynamics(
        self,
        dynamics: Callable[[Array, Array], Array],
        state: Array,
        inputs: Array,
        physical_coordinates: bool,
    ) -> Array:
        if not physical_coordinates:
            return dynamics(state, inputs)
        physical_state = self.denormalize_state(state)
        physical_input = self.denormalize_input(inputs)
        physical_next = dynamics(physical_state, physical_input)
        return self.normalize_state(physical_next)

    def _bilinear_regressor(self, lifted: Array, inputs: Array) -> Array:
        interaction_state = self._bilinear_interaction_state(lifted)
        interactions = tuple(
            interaction_state * inputs[index : index + 1, :]
            for index in range(self.nu)
        )
        return np.vstack((lifted, *interactions, inputs))

    def _bilinear_interaction_state(self, lifted: Array) -> Array:
        if lifted.shape[0] != self.n_lift:
            raise ValueError(f"lifted state must have {self.n_lift} rows")
        if self.n_lift <= self.delay_dim:
            raise ValueError("bilinear lift requires a final constant observable")
        if not np.allclose(lifted[-1, :], 1.0, rtol=0.0, atol=1e-12):
            raise ValueError("bilinear lift must end with the constant observable 1")
        return lifted[:-1, :]

    def _validate_bilinear_result(
        self, learned_model: BilinearEDMDResult
    ) -> None:
        if learned_model.A.shape != (self.n_lift, self.n_lift):
            raise ValueError("bilinear A has incompatible shape")
        if learned_model.B.shape != (self.n_lift, self.nu):
            raise ValueError("bilinear B has incompatible shape")
        if len(learned_model.H) != self.nu:
            raise ValueError("bilinear H must contain one matrix per input")
        expected_h_shape = (self.n_lift, self.n_lift - 1)
        if any(matrix.shape != expected_h_shape for matrix in learned_model.H):
            raise ValueError("a bilinear H matrix has incompatible shape")
        if learned_model.C.shape != (self.delay_dim, self.n_lift):
            raise ValueError("bilinear C has incompatible shape")

    @staticmethod
    def _validate_physical_range(
        bounds: tuple[Array, Array] | None, dimension: int, name: str
    ) -> tuple[Array, Array] | None:
        if bounds is None:
            return None
        lower = np.asarray(bounds[0], dtype=float).reshape(-1)
        upper = np.asarray(bounds[1], dtype=float).reshape(-1)
        if lower.shape != (dimension,) or upper.shape != (dimension,):
            raise ValueError(f"{name} bounds must each contain {dimension} entries")
        if np.any(~np.isfinite(lower)) or np.any(~np.isfinite(upper)):
            raise ValueError(f"{name} bounds must be finite")
        if np.any(upper <= lower):
            raise ValueError(f"{name} upper bounds must exceed lower bounds")
        return lower[:, None], upper[:, None]

    @staticmethod
    def _validate_indices(
        indices: Sequence[int], dimension: int, name: str
    ) -> Array:
        array = np.asarray(tuple(indices), dtype=int)
        if array.ndim != 1:
            raise ValueError(f"{name} must be one-dimensional")
        if np.any(array < 0) or np.any(array >= dimension):
            raise ValueError(f"{name} contains an out-of-range index")
        if np.unique(array).size != array.size:
            raise ValueError(f"{name} contains duplicate indices")
        return array

    @staticmethod
    def _coordinate_range(
        dimension: int,
        normalized_range: tuple[float, float],
        physical_range: tuple[Array, Array] | None,
        passthrough_indices: Array,
    ) -> tuple[Array, Array]:
        lower = np.full((dimension, 1), normalized_range[0], dtype=float)
        upper = np.full((dimension, 1), normalized_range[1], dtype=float)
        if passthrough_indices.size:
            if physical_range is None:
                raise ValueError("passthrough coordinates require physical bounds")
            physical_lower, physical_upper = physical_range
            lower[passthrough_indices, :] = physical_lower[passthrough_indices, :]
            upper[passthrough_indices, :] = physical_upper[passthrough_indices, :]
        return lower, upper

    @classmethod
    def _preserve_coordinates(
        cls,
        original: Array,
        transformed: Array,
        indices: Array,
        dimension: int,
        name: str,
    ) -> Array:
        if not indices.size:
            return transformed
        original_columns, squeeze = cls._as_columns(original, dimension, name)
        transformed_columns, _ = cls._as_columns(transformed, dimension, name)
        result = transformed_columns.copy()
        result[indices, :] = original_columns[indices, :]
        return result[:, 0] if squeeze else result

    @classmethod
    def _normalize(
        cls,
        values: Array,
        physical_range: tuple[Array, Array] | None,
        normalized_range: tuple[float, float],
        dimension: int,
        name: str,
    ) -> Array:
        if physical_range is None:
            raise ValueError(f"physical_{name}_range was not configured")
        columns, squeeze = cls._as_columns(values, dimension, name)
        lower, upper = physical_range
        normalized_min, normalized_max = normalized_range
        result = normalized_min + (normalized_max - normalized_min) * (
            (columns - lower) / (upper - lower)
        )
        return result[:, 0] if squeeze else result

    @classmethod
    def _denormalize(
        cls,
        values: Array,
        physical_range: tuple[Array, Array] | None,
        normalized_range: tuple[float, float],
        dimension: int,
        name: str,
    ) -> Array:
        if physical_range is None:
            raise ValueError(f"physical_{name}_range was not configured")
        columns, squeeze = cls._as_columns(values, dimension, name)
        lower, upper = physical_range
        normalized_min, normalized_max = normalized_range
        if normalized_max <= normalized_min:
            raise ValueError(f"{name}_range upper bound must exceed lower bound")
        result = lower + (upper - lower) * (
            (columns - normalized_min) / (normalized_max - normalized_min)
        )
        return result[:, 0] if squeeze else result

    @staticmethod
    def _as_columns(values: Array, dimension: int, name: str) -> tuple[Array, bool]:
        array = np.asarray(values, dtype=float)
        if array.ndim == 1:
            if array.shape != (dimension,):
                raise ValueError(f"{name} must contain {dimension} entries")
            return array[:, None], True
        if array.ndim != 2 or array.shape[0] != dimension:
            raise ValueError(f"{name} must have shape ({dimension}, N)")
        return array, False

    @staticmethod
    def _require_finite(value: Array, name: str) -> None:
        if not np.all(np.isfinite(value)):
            raise ValueError(f"{name} contains NaN or infinity")
