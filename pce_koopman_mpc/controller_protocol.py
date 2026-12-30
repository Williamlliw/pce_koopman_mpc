"""Algorithm-independent controller boundary for baseline experiments."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np


@dataclass(frozen=True)
class ControllerOutput:
    """Normalized result returned by one controller solve call."""

    control: np.ndarray
    control_sequence: np.ndarray
    solver_status: str
    objective: float
    solve_time_s: float
    failure_reason: str | None = None
    predicted_mean: np.ndarray | None = None
    predicted_standard_deviation: np.ndarray | None = None
    minimum_height_risk_margin_m: float = np.nan
    diagnostics: dict[str, Any] = field(default_factory=dict)


class ControllerProtocol(Protocol):
    """Common external interface used by the single-trial runner."""

    def reset(self, initial_measurement: np.ndarray, previous_control: np.ndarray) -> None:
        ...

    def solve(
        self, measurement: np.ndarray, previous_control: np.ndarray
    ) -> ControllerOutput:
        ...
