"""Closed-loop orchestration for deterministic Koopman MPC."""

from dataclasses import dataclass
import time
from typing import Callable

import numpy as np

from .controller import KoopmanMPC
from .model import EDMDResult, KoopmanModel


Array = np.ndarray


@dataclass(frozen=True)
class ClosedLoopResult:
    time: Array
    state: Array
    output: Array
    control: Array
    stage_cost: Array
    solve_time: Array


def simulate_closed_loop(
    model: KoopmanModel,
    learned_model: EDMDResult,
    controller: KoopmanMPC,
    dynamics: Callable[[Array, Array], Array],
    output_matrix: Array,
    initial_state: Array,
    n_steps: int,
) -> ClosedLoopResult:
    """Run deterministic-model K-MPC against the supplied plant dynamics."""
    delay_state, current_state = model.initialize_delay_state(
        initial_state, dynamics, output_matrix
    )
    state_record = np.zeros((model.nx, n_steps + 1))
    output_record = np.zeros((model.ny, n_steps + 1))
    control_record = np.zeros((model.nu, n_steps))
    cost_record = np.zeros(n_steps)
    solve_time = np.zeros(n_steps)
    state_record[:, :1] = current_state
    output_record[:, :1] = output_matrix @ current_state

    for step in range(n_steps):
        current_time = step * controller.sample_time
        lifted_state = model.lift(delay_state)
        started = time.perf_counter()
        sequence, cost = controller.solve(
            lifted_state, current_time, learned_model.A, learned_model.B
        )
        solve_time[step] = time.perf_counter() - started
        control = sequence[: model.nu, :]

        current_state = dynamics(current_state, control)
        next_output = output_matrix @ current_state
        delay_state, _ = model.update_delay_state(
            delay_state, next_output, control
        )
        state_record[:, step + 1 : step + 2] = current_state
        output_record[:, step + 1 : step + 2] = next_output
        control_record[:, step : step + 1] = control
        cost_record[step] = cost

    return ClosedLoopResult(
        time=np.arange(n_steps + 1) * controller.sample_time,
        state=state_record,
        output=output_record,
        control=control_record,
        stage_cost=cost_record,
        solve_time=solve_time,
    )
