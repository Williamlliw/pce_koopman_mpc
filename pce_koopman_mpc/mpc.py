"""Hopper-specific frozen-bilinear Koopman MPC QP.

The general :mod:`koopman_mpc` controller deliberately remains unchanged.
This local controller adds the stage-3 risk, attitude, terminal-cost, and first
control-increment terms described in ``algorithm/pk_mpc.md``.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import casadi as ca
import numpy as np

from pce_koopman_mpc.koopman import BilinearEDMDResult, KoopmanModel
from pce_koopman_mpc.hopper_closed_loop import (
    ATTITUDE,
    ATTITUDE_STD,
    PCE_KOOPMAN_STATE_SIZE,
    POSITION_STD,
)
from pce_koopman_mpc.hopper import Hopper


HORIZON = 40
POSITION_TOLERANCE = 3.0
MAXIMUM_RUN_TIME = 200.0
THETA_MAX = np.pi / 3.0
ATTITUDE_CHANCE_LOWER_BOUND = np.array(
    [np.pi / 2.0 - THETA_MAX, -THETA_MAX]
)
ATTITUDE_CHANCE_UPPER_BOUND = np.array(
    [np.pi / 2.0 + THETA_MAX, THETA_MAX]
)

# Shared Gaussian chance-constraint multiplier.  Both the predicted-height
# constraint and the thrust-command tightening use this single definition.
CHANCE_CONSTRAINT_KAPPA = 1.96  # Phi(1.96)=0.975 for a one-sided Gaussian bound.

# Predicted-height chance constraint. The mean height is normalized by 1000 m,
# while its standard deviation remains in physical metres. Express both terms
# in normalized-height coordinates inside the QP.
HEIGHT_ORIGINAL_LOWER_BOUND = 0.0
HEIGHT_ORIGINAL_UPPER_BOUND = np.inf
HEIGHT_CHANCE_LOWER_BOUND = HEIGHT_ORIGINAL_LOWER_BOUND
HEIGHT_CHANCE_UPPER_BOUND = HEIGHT_ORIGINAL_UPPER_BOUND
HEIGHT_NORMALIZED_MEAN_SCALE = 1000.0
HEIGHT_PHYSICAL_STD_TO_NORMALIZED_SCALE = 1.0 / HEIGHT_NORMALIZED_MEAN_SCALE
HEIGHT_MEAN_STATE_INDEX = 1
HEIGHT_STANDARD_DEVIATION_STATE_INDEX = POSITION_STD.start + 1
HEIGHT_MEAN_INTERMEDIATE_INDEX = 1
HEIGHT_STANDARD_DEVIATION_INTERMEDIATE_INDEX = 6

# Commanded-thrust chance constraint.  Preserve the complete conversion from
# physical bounds/noise to model coordinates and then to tightened bounds.
THRUST_ORIGINAL_LOWER_BOUND = 100.0  # N
THRUST_ORIGINAL_UPPER_BOUND = 4000.0  # N
DEFAULT_SAMPLE_TIME = 0.05  # s
THRUST_NOISE_INTENSITY = 60.0  # N sqrt(s)
THRUST_NORMALIZATION_OFFSET = 2000.0  # N
THRUST_NORMALIZATION_SCALE = 2000.0  # N
NORMALIZED_THRUST_ORIGINAL_LOWER_BOUND = (
    THRUST_ORIGINAL_LOWER_BOUND - THRUST_NORMALIZATION_OFFSET
) / THRUST_NORMALIZATION_SCALE
NORMALIZED_THRUST_ORIGINAL_UPPER_BOUND = (
    THRUST_ORIGINAL_UPPER_BOUND - THRUST_NORMALIZATION_OFFSET
) / THRUST_NORMALIZATION_SCALE
THRUST_EQUIVALENT_STANDARD_DEVIATION = (
    THRUST_NOISE_INTENSITY / np.sqrt(DEFAULT_SAMPLE_TIME)
)
NORMALIZED_THRUST_EQUIVALENT_STANDARD_DEVIATION = (
    THRUST_EQUIVALENT_STANDARD_DEVIATION / THRUST_NORMALIZATION_SCALE
)

OUTPUT_WEIGHT = np.diag([50.0, 50.0, 50.0, 1.0, 1.0, 1.0, 0.01, 0.01])
INPUT_WEIGHT = 0.01 * np.eye(3)
DELTA_INPUT_WEIGHT = 0.1 * np.eye(3)
TERMINAL_WEIGHT = np.diag(
    [100.0, 100.0, 100.0, 10.0, 10.0, 10.0, 5.0, 5.0]
)
OUTPUT_REFERENCE = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, np.pi / 2.0, 0.0])
INPUT_REFERENCE = np.array([-1.0, np.pi / 2.0, 0.0])


@dataclass(frozen=True)
class GaussianChanceConstraintBounds:
    """Scalar Gaussian chance bounds expressed in one coordinate system."""

    original_lower_bound: float
    original_upper_bound: float
    standard_deviation: float
    kappa: float

    def __post_init__(self) -> None:
        values = (
            self.original_lower_bound,
            self.original_upper_bound,
            self.standard_deviation,
            self.kappa,
        )
        if any(np.isnan(value) for value in values):
            raise ValueError("chance-constraint parameters cannot contain NaN")
        if self.original_lower_bound > self.original_upper_bound:
            raise ValueError("the original lower bound cannot exceed the upper bound")
        if self.standard_deviation < 0.0 or not np.isfinite(self.standard_deviation):
            raise ValueError("standard_deviation must be finite and nonnegative")
        if self.kappa < 0.0 or not np.isfinite(self.kappa):
            raise ValueError("kappa must be finite and nonnegative")
        if self.tightened_lower_bound > self.tightened_upper_bound:
            raise ValueError("chance-constraint tightening produces inconsistent bounds")

    @property
    def tightened_lower_bound(self) -> float:
        """Return lower + kappa * sigma."""
        return self.original_lower_bound + self.kappa * self.standard_deviation

    @property
    def tightened_upper_bound(self) -> float:
        """Return upper - kappa * sigma."""
        return self.original_upper_bound - self.kappa * self.standard_deviation


def normalized_thrust_chance_constraint(
    *,
    kappa: float = CHANCE_CONSTRAINT_KAPPA,
    thrust_noise_intensity: float = THRUST_NOISE_INTENSITY,
    sample_time: float = DEFAULT_SAMPLE_TIME,
) -> GaussianChanceConstraintBounds:
    """Build the thrust bound from the interval-equivalent thrust deviation."""
    intensity = float(thrust_noise_intensity)
    time_step = float(sample_time)
    if intensity < 0.0 or not np.isfinite(intensity):
        raise ValueError("thrust_noise_intensity must be finite and nonnegative")
    if time_step <= 0.0 or not np.isfinite(time_step):
        raise ValueError("sample_time must be positive and finite")
    physical_standard_deviation = intensity / np.sqrt(time_step)
    normalized_standard_deviation = (
        physical_standard_deviation / THRUST_NORMALIZATION_SCALE
    )
    return GaussianChanceConstraintBounds(
        original_lower_bound=NORMALIZED_THRUST_ORIGINAL_LOWER_BOUND,
        original_upper_bound=NORMALIZED_THRUST_ORIGINAL_UPPER_BOUND,
        standard_deviation=normalized_standard_deviation,
        kappa=float(kappa),
    )


NORMALIZED_THRUST_CHANCE_CONSTRAINT = normalized_thrust_chance_constraint()
NORMALIZED_THRUST_LOWER_BOUND = (
    NORMALIZED_THRUST_CHANCE_CONSTRAINT.tightened_lower_bound
)
NORMALIZED_THRUST_UPPER_BOUND = (
    NORMALIZED_THRUST_CHANCE_CONSTRAINT.tightened_upper_bound
)
THRUST_TIGHTENED_LOWER_BOUND = (
    THRUST_NORMALIZATION_OFFSET
    + THRUST_NORMALIZATION_SCALE * NORMALIZED_THRUST_LOWER_BOUND
)
THRUST_TIGHTENED_UPPER_BOUND = (
    THRUST_NORMALIZATION_OFFSET
    + THRUST_NORMALIZATION_SCALE * NORMALIZED_THRUST_UPPER_BOUND
)
NORMALIZED_INPUT_LOWER_BOUND = np.array(
    [NORMALIZED_THRUST_LOWER_BOUND, np.pi / 6.0, -np.pi / 3.0]
)
NORMALIZED_INPUT_UPPER_BOUND = np.array(
    [NORMALIZED_THRUST_UPPER_BOUND, 5.0 * np.pi / 6.0, np.pi / 3.0]
)


class MPCSolveError(RuntimeError):
    """Raised only when qpOASES explicitly fails to solve a closed-loop QP."""


@dataclass(frozen=True)
class HopperMPCDefinition:
    """Numerical definition retained for inspection and regression tests."""

    horizon: int
    output_weight: np.ndarray
    input_weight: np.ndarray
    delta_input_weight: np.ndarray
    terminal_weight: np.ndarray
    state_constraint_matrix: np.ndarray | None
    state_lower_bound: np.ndarray
    state_upper_bound: np.ndarray
    input_lower_bound: np.ndarray
    input_upper_bound: np.ndarray
    terminal_constraint_matrix: np.ndarray | None
    terminal_value: np.ndarray
    output_reference: np.ndarray = field(default_factory=lambda: OUTPUT_REFERENCE.copy())
    input_reference: np.ndarray = field(default_factory=lambda: INPUT_REFERENCE.copy())
    chance_constraint_kappa: float = CHANCE_CONSTRAINT_KAPPA
    thrust_chance_constraint: GaussianChanceConstraintBounds = field(
        default_factory=normalized_thrust_chance_constraint
    )


def hopper_mpc_definition(
    horizon: int = HORIZON,
    *,
    chance_constraint_kappa: float = CHANCE_CONSTRAINT_KAPPA,
    thrust_noise_intensity: float = THRUST_NOISE_INTENSITY,
    sample_time: float = DEFAULT_SAMPLE_TIME,
) -> HopperMPCDefinition:
    """Return the agreed stage-3 weights and constraints in model coordinates."""
    if int(horizon) != horizon or int(horizon) < 1:
        raise ValueError("horizon must be a positive integer")
    kappa = float(chance_constraint_kappa)
    thrust_constraint = normalized_thrust_chance_constraint(
        kappa=kappa,
        thrust_noise_intensity=thrust_noise_intensity,
        sample_time=sample_time,
    )

    # Height mean is normalized by 1000 m; height standard deviation is kept
    # physical, so convert it to normalized coordinates in the risk expression.
    # Rows: height risk, phi lower/upper chance expressions, psi lower/upper.
    state_matrix = np.zeros((5, PCE_KOOPMAN_STATE_SIZE))
    state_matrix[0, HEIGHT_MEAN_STATE_INDEX] = 1.0
    state_matrix[0, HEIGHT_STANDARD_DEVIATION_STATE_INDEX] = (
        -kappa * HEIGHT_PHYSICAL_STD_TO_NORMALIZED_SCALE
    )
    state_matrix[1, ATTITUDE.start] = 1.0
    state_matrix[1, ATTITUDE_STD.start] = -kappa
    state_matrix[2, ATTITUDE.start] = 1.0
    state_matrix[2, ATTITUDE_STD.start] = kappa
    state_matrix[3, ATTITUDE.start + 1] = 1.0
    state_matrix[3, ATTITUDE_STD.start + 1] = -kappa
    state_matrix[4, ATTITUDE.start + 1] = 1.0
    state_matrix[4, ATTITUDE_STD.start + 1] = kappa
    state_lower = np.array(
        [
            HEIGHT_CHANCE_LOWER_BOUND,
            ATTITUDE_CHANCE_LOWER_BOUND[0],
            -np.inf,
            ATTITUDE_CHANCE_LOWER_BOUND[1],
            -np.inf,
        ]
    )
    state_upper = np.array(
        [
            HEIGHT_CHANCE_UPPER_BOUND,
            np.inf,
            ATTITUDE_CHANCE_UPPER_BOUND[0],
            np.inf,
            ATTITUDE_CHANCE_UPPER_BOUND[1],
        ]
    )

    input_lower = np.array(
        [thrust_constraint.tightened_lower_bound, np.pi / 6.0, -np.pi / 3.0]
    )
    input_upper = np.array(
        [
            thrust_constraint.tightened_upper_bound,
            5.0 * np.pi / 6.0,
            np.pi / 3.0,
        ]
    )

    return HopperMPCDefinition(
        horizon=int(horizon),
        output_weight=OUTPUT_WEIGHT.copy(),
        input_weight=INPUT_WEIGHT.copy(),
        delta_input_weight=DELTA_INPUT_WEIGHT.copy(),
        terminal_weight=TERMINAL_WEIGHT.copy(),
        state_constraint_matrix=state_matrix,
        state_lower_bound=state_lower,
        state_upper_bound=state_upper,
        input_lower_bound=input_lower,
        input_upper_bound=input_upper,
        terminal_constraint_matrix=None,
        terminal_value=np.empty(0),
        chance_constraint_kappa=kappa,
        thrust_chance_constraint=thrust_constraint,
    )


def effective_input_matrix(
    learned_model: BilinearEDMDResult, lifted_state: np.ndarray
) -> np.ndarray:
    """Freeze the bilinear interaction at the current lifted feedback state."""
    lifted = np.asarray(lifted_state, dtype=float).reshape(-1)
    if lifted.shape != (learned_model.A.shape[0],):
        raise ValueError("lifted_state has an incompatible dimension")
    if not np.isclose(lifted[-1], 1.0, rtol=0.0, atol=1e-12):
        raise ValueError("the final lifted coordinate must be the constant one")
    if len(learned_model.H) != learned_model.B.shape[1]:
        raise ValueError("one bilinear interaction matrix is required per input")
    interaction_state = lifted[:-1]
    columns = []
    for matrix in learned_model.H:
        matrix = np.asarray(matrix, dtype=float)
        if matrix.shape != (learned_model.A.shape[0], interaction_state.size):
            raise ValueError("a bilinear interaction matrix has an incompatible shape")
        columns.append(matrix @ interaction_state)
    return np.asarray(learned_model.B, dtype=float) + np.column_stack(columns)


def normalized_hover_input(model: KoopmanModel, hopper: Hopper) -> np.ndarray:
    """Return the initial previous input, using the initial lunar hover thrust."""
    physical = np.array(
        [hopper.initial_mass * hopper.lunar_gravity, np.pi / 2.0, 0.0]
    )
    return np.asarray(model.normalize_input(physical), dtype=float).reshape(3)


class PreparedBilinearInput:
    """Snapshot a fixed learned model's input maps for repeated frozen evaluations.

    Prepare a new instance after changing B or H. The standalone
    effective_input_matrix function remains available for uncached evaluations.
    """

    def __init__(self, learned_model: BilinearEDMDResult) -> None:
        self._B = _real_array(learned_model.B, "B", 2)
        self.nz, self.nu = self._B.shape
        if learned_model.A.shape != (self.nz, self.nz) or self.nu < 1 or self.nz < 2:
            raise ValueError("incompatible bilinear model dimensions")
        if len(learned_model.H) != self.nu:
            raise ValueError("one bilinear interaction matrix is required per input")
        matrices = [_real_array(matrix, "H", 2) for matrix in learned_model.H]
        if any(matrix.shape != (self.nz, self.nz - 1) for matrix in matrices):
            raise ValueError("a bilinear interaction matrix has an incompatible shape")
        self._H = np.ascontiguousarray(np.vstack(matrices))

    def __call__(self, lifted_state: np.ndarray) -> np.ndarray:
        lifted = np.asarray(lifted_state, dtype=float).reshape(-1)
        if lifted.shape != (self.nz,) or not np.all(np.isfinite(lifted)):
            raise ValueError("lifted_state must be finite and have the model dimension")
        if not np.isclose(lifted[-1], 1.0, rtol=0.0, atol=1e-12):
            raise ValueError("the final lifted coordinate must be the constant one")
        return self._B + (self._H @ lifted[:-1]).reshape(self.nu, self.nz).T


def _real_array(value: np.ndarray, name: str, ndim: int, *, bounds: bool = False) -> np.ndarray:
    """Own an immutable real-valued configuration array."""
    if np.iscomplexobj(value):
        raise ValueError(f"{name} must be real")
    array = np.array(value, dtype=float, copy=True)
    if array.ndim != ndim or np.any(np.isnan(array)) or (
        not bounds and not np.all(np.isfinite(array))
    ):
        raise ValueError(f"{name} must be a finite real {ndim}-D array")
    array.setflags(write=False)
    return array


def hopper_prediction_mappings(
    n_lift: int,
    *,
    chance_constraint_kappa: float = CHANCE_CONSTRAINT_KAPPA,
) -> tuple[np.ndarray, ...]:
    """Default z -> p -> output/process maps from improve_mpc.md."""
    if n_lift < PCE_KOOPMAN_STATE_SIZE:
        raise ValueError(
            "the hopper mappings require at least "
            f"{PCE_KOOPMAN_STATE_SIZE} lifted coordinates"
        )
    S_p = np.eye(n_lift)[[0, 1, 2, 3, 4, 5, 10, 7, 8, 15, 16]]
    S_y = np.eye(11)[[0, 1, 2, 3, 4, 5, 7, 8]]
    S_c = np.zeros((5, 11))
    S_c[0, HEIGHT_MEAN_INTERMEDIATE_INDEX] = 1.0
    S_c[0, HEIGHT_STANDARD_DEVIATION_INTERMEDIATE_INDEX] = (
        -float(chance_constraint_kappa) * HEIGHT_PHYSICAL_STD_TO_NORMALIZED_SCALE
    )
    kappa = float(chance_constraint_kappa)
    S_c[1, 7], S_c[1, 9] = 1.0, -kappa
    S_c[2, 7], S_c[2, 9] = 1.0, kappa
    S_c[3, 8], S_c[3, 10] = 1.0, -kappa
    S_c[4, 8], S_c[4, 10] = 1.0, kappa
    S_f = np.zeros((0, 11))
    return S_p, S_y, S_c, S_f


class HopperKoopmanMPC:
    """Condensed QP for the frozen-bilinear hopper model."""

    def __init__(
        self,
        n_lift: int,
        sample_time: float,
        definition: HopperMPCDefinition,
        initial_control: np.ndarray,
        *,
        S_p: np.ndarray | None = None,
        S_y: np.ndarray | None = None,
        S_c: np.ndarray | None = None,
        S_f: np.ndarray | None = None,
    ) -> None:
        self.n_lift = int(n_lift)
        self.sample_time = float(sample_time)
        if self.n_lift != n_lift or self.n_lift < 1:
            raise ValueError("n_lift must be a positive integer")
        if not np.isfinite(self.sample_time) or self.sample_time <= 0:
            raise ValueError("sample_time must be positive and finite")
        if int(definition.horizon) != definition.horizon or definition.horizon < 1:
            raise ValueError("horizon must be a positive integer")
        mappings = (S_p, S_y, S_c, S_f)
        if all(matrix is None for matrix in mappings):
            mappings = hopper_prediction_mappings(
                self.n_lift,
                chance_constraint_kappa=definition.chance_constraint_kappa,
            )
        elif any(matrix is None for matrix in mappings):
            raise ValueError("provide all of S_p, S_y, S_c and S_f")
        self._mappings = tuple(
            _real_array(matrix, name, 2)
            for matrix, name in zip(mappings, ("S_p", "S_y", "S_c", "S_f"))
        )
        self.np = self.S_p.shape[0]
        self.ny, self.nc, self.nf = (matrix.shape[0] for matrix in self._mappings[1:])
        if self.np < 1 or self.ny < 1 or self.S_p.shape[1] != self.n_lift or any(
            matrix.shape[1] != self.np for matrix in self._mappings[1:]
        ):
            raise ValueError("prediction mappings have incompatible dimensions")
        arrays = {}
        for name in ("output_weight", "terminal_weight", "input_weight", "delta_input_weight"):
            arrays[name] = _real_array(getattr(definition, name), name, 2)
        self.nu = arrays["input_weight"].shape[0]
        if self.nu < 1:
            raise ValueError("at least one input is required")
        for name, size in (("output_weight", self.ny), ("terminal_weight", self.ny),
                           ("input_weight", self.nu), ("delta_input_weight", self.nu)):
            weight = arrays[name]
            if weight.shape != (size, size) or not np.allclose(weight, weight.T, rtol=1e-12, atol=1e-12):
                raise ValueError(f"{name} must be symmetric with shape {(size, size)}")
            if np.linalg.eigvalsh(weight).min() < -1e-12 * max(1.0, np.linalg.norm(weight, ord=2)):
                raise ValueError(f"{name} must be positive semidefinite")
            arrays[name] = _real_array(0.5 * (weight + weight.T), name, 2)
        for name, size in (("output_reference", self.ny), ("input_reference", self.nu),
                           ("terminal_value", self.nf), ("state_lower_bound", self.nc),
                           ("state_upper_bound", self.nc), ("input_lower_bound", self.nu),
                           ("input_upper_bound", self.nu)):
            arrays[name] = _real_array(getattr(definition, name), name, 1, bounds="bound" in name)
            if arrays[name].shape != (size,):
                raise ValueError(f"{name} must have shape {(size,)}")
        for prefix in ("state", "input"):
            lower, upper = arrays[f"{prefix}_lower_bound"], arrays[f"{prefix}_upper_bound"]
            if np.any(lower > upper) or np.any(np.isposinf(lower)) or np.any(np.isneginf(upper)):
                raise ValueError(f"{prefix} bounds are inconsistent")
        # Legacy matrices are optional assertions, never an alternative computation path.
        # Custom mappings outside the 17-D statistical state use None for these fields.
        for name, mapping in (("state_constraint_matrix", self.S_c),
                              ("terminal_constraint_matrix", self.S_f)):
            legacy = getattr(definition, name)
            if legacy is not None:
                legacy = _real_array(legacy, name, 2)
                if (
                    legacy.shape != (mapping.shape[0], PCE_KOOPMAN_STATE_SIZE)
                    or self.n_lift < PCE_KOOPMAN_STATE_SIZE
                ):
                    raise ValueError(
                        f"{name} must act on the {PCE_KOOPMAN_STATE_SIZE}-D "
                        "statistical state"
                    )
                extended = np.pad(
                    legacy,
                    ((0, 0), (0, self.n_lift - PCE_KOOPMAN_STATE_SIZE)),
                )
                if not np.allclose(mapping @ self.S_p, extended, rtol=1e-12, atol=1e-12):
                    raise ValueError(f"{name} disagrees with the explicit prediction mappings")
            arrays[name] = legacy
        self._definition = replace(definition, horizon=int(definition.horizon), **arrays)
        self.initial_control = _real_array(initial_control, "initial_control", 1)
        if self.initial_control.shape != (self.nu,):
            raise ValueError("initial_control has an incompatible dimension")
        self.control_sequence = np.tile(self.initial_control, self.horizon).reshape(-1, 1)
        self._solver = None
        self._cached_a: np.ndarray | None = None
        self._P_minus: np.ndarray | None = None
        self._P_plus: np.ndarray | None = None
        self._process_map: np.ndarray | None = None
        self._process_free: np.ndarray | None = None
        self._map = np.vstack((self.S_y, self.S_c, self.S_f))
        lag = np.arange(self.horizon + 1)[:, None] - 1 - np.arange(self.horizon)[None, :]
        self._valid_lag = lag >= 0
        self._safe_lag = np.maximum(lag, 0)
        d = self.definition
        difference = np.kron(np.eye(self.horizon) - np.eye(self.horizon, k=-1), np.eye(self.nu))
        self._fixed_hessian = 2.0 * (
            np.kron(np.eye(self.horizon), d.input_weight)
            + difference.T @ np.kron(np.eye(self.horizon), d.delta_input_weight) @ difference
        )
        self._input_gradient = np.tile(-2.0 * d.input_weight @ d.input_reference, self.horizon)
        self._input_constant = self.horizon * float(d.input_reference @ d.input_weight @ d.input_reference)
        self._lower_input = np.tile(d.input_lower_bound, self.horizon)
        self._upper_input = np.tile(d.input_upper_bound, self.horizon)
        self._output_weights = np.concatenate((
            np.broadcast_to(d.output_weight, (self.horizon, self.ny, self.ny)),
            d.terminal_weight[None],
        ))
        self._output_diagonal = None
        if all(np.array_equal(w, np.diag(np.diag(w))) for w in (d.output_weight, d.terminal_weight)):
            self._output_diagonal = np.diagonal(self._output_weights, axis1=1, axis2=2).reshape(-1)

    @property
    def definition(self) -> HopperMPCDefinition:
        """Configuration is fixed; construct a new controller to change it."""
        return self._definition

    @property
    def horizon(self) -> int:
        return self.definition.horizon

    @property
    def S_p(self) -> np.ndarray:
        return self._mappings[0]

    @property
    def S_y(self) -> np.ndarray:
        return self._mappings[1]

    @property
    def S_c(self) -> np.ndarray:
        return self._mappings[2]

    @property
    def S_f(self) -> np.ndarray:
        return self._mappings[3]

    def build(
        self,
        A: np.ndarray | None = None,
        *,
        qpoases_print_level: str = "none",
    ) -> None:
        """Build the qpOASES interface and optionally cache ``S_p A**k``.

        ``A`` is fixed for the learned Koopman model, so passing it here moves
        the prediction-projection preprocessing out of the first online
        ``solve()`` call.  If it is omitted, the projections are still built
        lazily by ``solve()`` for backwards compatibility.  ``qpoases_print_level``
        accepts the CasADi qpOASES levels ``none``, ``low``, ``medium`` and
        ``high``.  Full linear-independence tests are enabled to make active-set
        updates robust when process constraints are nearly dependent.
        """
        print_level = str(qpoases_print_level).lower()
        allowed_print_levels = {"none", "low", "medium", "high"}
        if print_level not in allowed_print_levels:
            raise ValueError(
                "qpoases_print_level must be one of "
                f"{sorted(allowed_print_levels)}"
            )
        decision_size = self.horizon * self.nu
        constraint_size = self.horizon * self.nc + self.nf
        qp_structure = {
            "h": ca.Sparsity.dense(decision_size, decision_size),
            "a": ca.Sparsity.dense(constraint_size, decision_size),
        }
        self._solver = ca.conic(
            f"hopper_pce_koopman_mpc_solver_{id(self)}",
            "qpoases",
            qp_structure,
            {
                "printLevel": print_level,
                "error_on_fail": False,
                "enableFullLITests": True,
            },
        )
        if A is not None:
            self._ensure_projections(np.asarray(A, dtype=float))

    def reset(self) -> None:
        """Reset the warm start to the agreed physical-hover input."""
        self.control_sequence = np.tile(self.initial_control, self.horizon).reshape(-1, 1)
        self._process_map = self._process_free = None

    def solve(
        self,
        lifted_state: np.ndarray,
        A: np.ndarray,
        B_eff: np.ndarray,
        previous_control: np.ndarray,
    ) -> tuple[np.ndarray, float]:
        """Solve one QP and reject only an explicit qpOASES failure status."""
        if self._solver is None:
            raise RuntimeError("build() must be called before solve()")
        lifted = np.asarray(lifted_state, dtype=float).reshape(self.n_lift)
        matrix_a = np.asarray(A, dtype=float)
        matrix_b = np.asarray(B_eff, dtype=float)
        previous = np.asarray(previous_control, dtype=float).reshape(self.nu)
        if matrix_a.shape != (self.n_lift, self.n_lift):
            raise ValueError("A has an incompatible shape")
        if matrix_b.shape != (self.n_lift, self.nu):
            raise ValueError("B_eff has an incompatible shape")

        self._process_map = self._process_free = None
        hessian, gradient, constraints, lower, upper, constant = (
            self._condensed_problem(lifted, matrix_a, matrix_b, previous)
        )
        warm_start = np.vstack(
            (self.control_sequence[self.nu :, :], self.control_sequence[-self.nu :, :])
        )
        try:
            result = self._solver(
                h=hessian,
                g=gradient,
                a=constraints,
                lba=lower,
                uba=upper,
                lbx=self._lower_input,
                ubx=self._upper_input,
                x0=warm_start,
            )
        except RuntimeError as error:
            raise MPCSolveError(f"qpOASES raised an error: {error}") from error

        statistics = self._solver.stats()
        if not bool(statistics.get("success", False)):
            status = statistics.get("return_status", "unknown failure")
            raise MPCSolveError(f"qpOASES failed explicitly: {status}")
        self.control_sequence = np.asarray(result["x"], dtype=float).reshape(-1, 1)
        return self.control_sequence.copy(), float(result["cost"]) + constant

    def _condensed_problem(
        self,
        initial_state: np.ndarray,
        A: np.ndarray,
        B_eff: np.ndarray,
        previous_control: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
        """Batch the lag responses; preserve costs at 0..N and constraints at 1..N."""
        self._ensure_projections(A)
        N, nu, ny = self.horizon, self.nu, self.ny
        decision_size = N * nu
        d = self.definition
        responses, free = self._prediction_responses(initial_state, B_eff)
        Ky = responses[:, :ny]
        Kc = responses[:, ny:ny + self.nc]
        Kf = responses[:, ny + self.nc:]
        fy, fc, ff = free[:, :ny], free[:, ny:ny + self.nc], free[:, ny + self.nc:]

        blocks = Ky[self._safe_lag] * self._valid_lag[:, :, None, None]
        My = blocks.transpose(0, 2, 1, 3).reshape((N + 1) * ny, decision_size)
        b = (fy - d.output_reference).reshape(-1)
        if self._output_diagonal is not None:
            weighted_map = self._output_diagonal[:, None] * My
            weighted_b = self._output_diagonal * b
        else:
            weighted_map = (self._output_weights @ My.reshape(N + 1, ny, decision_size)).reshape(My.shape)
            weighted_b = (self._output_weights @ b.reshape(N + 1, ny, 1)).reshape(-1)
        hessian = self._fixed_hessian + 2.0 * My.T @ weighted_map
        gradient = self._input_gradient + 2.0 * My.T @ weighted_b
        gradient[:nu] -= 2.0 * d.delta_input_weight @ previous_control
        constant = float(b @ weighted_b) + self._input_constant + float(
            previous_control @ d.delta_input_weight @ previous_control
        )

        blocks_c = Kc[self._safe_lag[1:]] * self._valid_lag[1:, :, None, None]
        Gc = blocks_c.transpose(0, 2, 1, 3).reshape(N * self.nc, decision_size)
        Gf = Kf[::-1].transpose(1, 0, 2).reshape(self.nf, decision_size)
        terminal_rhs = d.terminal_value - ff[N]
        self._process_map = Gc
        self._process_free = fc[1:].reshape(-1)
        return (
            0.5 * (hessian + hessian.T),
            gradient,
            np.vstack((Gc, Gf)),
            np.concatenate(((d.state_lower_bound - fc[1:]).reshape(-1), terminal_rhs)),
            np.concatenate(((d.state_upper_bound - fc[1:]).reshape(-1), terminal_rhs)),
            constant,
        )

    def _prediction_responses(self, initial_state: np.ndarray, B_eff: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Compute all distinct input lags and free responses using the shared p."""
        N, nu = self.horizon, self.nu
        K = (self._P_minus @ B_eff).reshape(N, self.np, nu)
        K_wide = K.transpose(1, 0, 2).reshape(self.np, N * nu)
        responses = (self._map @ K_wide).reshape(-1, N, nu).transpose(1, 0, 2)
        p_free = (self._P_plus @ initial_state).reshape(N + 1, self.np)
        return responses, p_free @ self._map.T

    def process_constraint_values(self, control_sequence: np.ndarray) -> np.ndarray:
        """Evaluate physical process expressions from the most recently assembled QP.

        Values are not bound residuals. Callers must explicitly select the row
        representing their diagnostic; arbitrary mappings need not contain risk.
        """
        if self._process_map is None or self._process_free is None:
            raise RuntimeError("assemble a QP before evaluating process constraints")
        controls = np.asarray(control_sequence, dtype=float).reshape(self.horizon * self.nu)
        return (self._process_map @ controls + self._process_free).reshape(self.horizon, self.nc)

    def process_constraint_margins(
        self, control_sequence: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return lower- and upper-bound margins for every process row.

        Infinite bounds intentionally produce infinite margins.  This keeps
        the diagnostic aligned with the generic QP inequalities while callers
        can select the finite lower/upper rows for each chance constraint.
        """
        values = self.process_constraint_values(control_sequence)
        lower = values - np.asarray(self.definition.state_lower_bound)[None, :]
        upper = np.asarray(self.definition.state_upper_bound)[None, :] - values
        return lower, upper

    def minimum_predicted_constraint(self, control_sequence: np.ndarray, *, row: int) -> float:
        """Minimum value of an explicitly selected process expression over 1..N."""
        if not isinstance(row, (int, np.integer)) or not 0 <= row < self.nc:
            raise ValueError("row must identify a configured process constraint")
        return float(np.min(self.process_constraint_values(control_sequence)[:, row]))

    def _ensure_projections(self, A: np.ndarray) -> None:
        """Cache S_p A**k; detect replacement and in-place changes of A."""
        if self._cached_a is not None and np.array_equal(self._cached_a, A):
            return
        if A.shape != (self.n_lift, self.n_lift) or not np.all(np.isfinite(A)):
            raise ValueError("A must be a finite square lifted-state matrix")
        P = np.empty((self.horizon + 1, self.np, self.n_lift))
        P[0] = self.S_p
        for lag in range(self.horizon):
            P[lag + 1] = P[lag] @ A
        self._P_plus = np.ascontiguousarray(P.reshape(-1, self.n_lift))
        self._P_minus = self._P_plus[:self.horizon * self.np]
        self._cached_a = A.copy()


def build_hopper_mpc(
    model: KoopmanModel,
    hopper: Hopper,
    *,
    horizon: int = HORIZON,
    chance_constraint_kappa: float = CHANCE_CONSTRAINT_KAPPA,
    A: np.ndarray | None = None,
    qpoases_print_level: str = "none",
) -> HopperKoopmanMPC:
    """Construct and build the project-local stage-3 MPC controller.

    Pass the fixed learned Koopman state matrix ``A`` to precompute the
    horizon projections during initialization.
    """
    definition = hopper_mpc_definition(
        horizon,
        chance_constraint_kappa=chance_constraint_kappa,
        thrust_noise_intensity=hopper.thrust_noise_std,
        sample_time=hopper.sample_time,
    )
    S_p, S_y, S_c, S_f = hopper_prediction_mappings(
        model.n_lift,
        chance_constraint_kappa=definition.chance_constraint_kappa,
    )
    controller = HopperKoopmanMPC(
        n_lift=model.n_lift,
        sample_time=hopper.sample_time,
        definition=definition,
        initial_control=normalized_hover_input(model, hopper),
        S_p=S_p, S_y=S_y, S_c=S_c, S_f=S_f,
    )
    controller.build(A, qpoases_print_level=qpoases_print_level)
    return controller


__all__ = [
    "CHANCE_CONSTRAINT_KAPPA",
    "DEFAULT_SAMPLE_TIME",
    "DELTA_INPUT_WEIGHT",
    "ATTITUDE_CHANCE_LOWER_BOUND",
    "ATTITUDE_CHANCE_UPPER_BOUND",
    "GaussianChanceConstraintBounds",
    "HEIGHT_CHANCE_LOWER_BOUND",
    "HEIGHT_CHANCE_UPPER_BOUND",
    "HEIGHT_MEAN_INTERMEDIATE_INDEX",
    "HEIGHT_MEAN_STATE_INDEX",
    "HEIGHT_NORMALIZED_MEAN_SCALE",
    "HEIGHT_PHYSICAL_STD_TO_NORMALIZED_SCALE",
    "HEIGHT_ORIGINAL_LOWER_BOUND",
    "HEIGHT_ORIGINAL_UPPER_BOUND",
    "HEIGHT_STANDARD_DEVIATION_INTERMEDIATE_INDEX",
    "HEIGHT_STANDARD_DEVIATION_STATE_INDEX",
    "HORIZON",
    "INPUT_REFERENCE",
    "INPUT_WEIGHT",
    "MAXIMUM_RUN_TIME",
    "MPCSolveError",
    "NORMALIZED_INPUT_LOWER_BOUND",
    "NORMALIZED_INPUT_UPPER_BOUND",
    "NORMALIZED_THRUST_CHANCE_CONSTRAINT",
    "NORMALIZED_THRUST_LOWER_BOUND",
    "NORMALIZED_THRUST_ORIGINAL_LOWER_BOUND",
    "NORMALIZED_THRUST_ORIGINAL_UPPER_BOUND",
    "NORMALIZED_THRUST_EQUIVALENT_STANDARD_DEVIATION",
    "NORMALIZED_THRUST_UPPER_BOUND",
    "OUTPUT_REFERENCE",
    "OUTPUT_WEIGHT",
    "POSITION_TOLERANCE",
    "PreparedBilinearInput",
    "HopperKoopmanMPC",
    "HopperMPCDefinition",
    "TERMINAL_WEIGHT",
    "THETA_MAX",
    "THRUST_NORMALIZATION_OFFSET",
    "THRUST_NORMALIZATION_SCALE",
    "THRUST_ORIGINAL_LOWER_BOUND",
    "THRUST_ORIGINAL_UPPER_BOUND",
    "THRUST_EQUIVALENT_STANDARD_DEVIATION",
    "THRUST_NOISE_INTENSITY",
    "THRUST_TIGHTENED_LOWER_BOUND",
    "THRUST_TIGHTENED_UPPER_BOUND",
    "build_hopper_mpc",
    "effective_input_matrix",
    "normalized_hover_input",
    "normalized_thrust_chance_constraint",
    "hopper_mpc_definition",
    "hopper_prediction_mappings",
]
