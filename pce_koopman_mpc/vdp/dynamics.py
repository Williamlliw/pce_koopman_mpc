"""Original Van der Pol SDE and its default simulation parameters."""
from __future__ import annotations
import numpy as np

MU = 1.0
NOISE_STD = 0.1
DT = 0.05
SEED = 42
INITIAL_LOW, INITIAL_HIGH = -1.0, 1.0

def drift(x: np.ndarray) -> np.ndarray:
    """Euler-Maruyama drift for x' = y, y' = mu(1-x^2)y-x."""
    return np.vstack((x[1], MU * (1.0 - x[0] ** 2) * x[1] - x[0]))


def simulate(initial: np.ndarray, steps: int, rng: np.random.Generator) -> np.ndarray:
    """Simulate independent paths with acceleration-channel Wiener noise."""
    paths = np.empty((steps + 1, 2, initial.shape[1]))
    paths[0] = initial
    x = initial.copy()
    for k in range(steps):
        x = x + DT * drift(x) + np.vstack((np.zeros(x.shape[1]),
                                             NOISE_STD * np.sqrt(DT) * rng.standard_normal(x.shape[1])))
        paths[k + 1] = x
    return paths

