"""Bilinear lifted-state prediction and decoding."""
from __future__ import annotations
import numpy as np
from pce_koopman_mpc.koopman import KoopmanModel, BilinearEDMDResult

def rollout_koopman_prediction_in_model_coordinates(
    model: KoopmanModel,
    learned_model: BilinearEDMDResult,
    initial_physical_state: np.ndarray,
    physical_inputs: np.ndarray,
) -> np.ndarray:
    """Recursively roll out all lifted coordinates and return decoded states."""
    normalized_inputs = model.normalize_input(physical_inputs)
    normalized_states = np.empty(
        (model.nx, normalized_inputs.shape[1] + 1), dtype=float
    )
    normalized_initial_state = model.normalize_state(initial_physical_state)
    current_lifted = model.lift(normalized_initial_state)[:, 0]
    normalized_states[:, 0] = learned_model.C @ current_lifted
    for step in range(normalized_inputs.shape[1]):
        current_lifted = model.predict_bilinear_lifted(
            learned_model,
            current_lifted,
            normalized_inputs[:, step],
        )
        normalized_states[:, step + 1] = learned_model.C @ current_lifted
    return normalized_states


def rollout_koopman_prediction(
    model: KoopmanModel,
    learned_model: BilinearEDMDResult,
    initial_physical_state: np.ndarray,
    physical_inputs: np.ndarray,
) -> np.ndarray:
    """Roll out entirely in model coordinates and restore all states once."""
    normalized_states = rollout_koopman_prediction_in_model_coordinates(
        model,
        learned_model,
        initial_physical_state,
        physical_inputs,
    )
    return model.denormalize_state(normalized_states)

