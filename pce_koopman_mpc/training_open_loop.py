"""Reusable sim2_hopper training with the original independent configuration."""
from __future__ import annotations
from pathlib import Path
from zipfile import BadZipFile
import numpy as np
from pce_koopman_mpc.koopman import KoopmanModel, BilinearEDMDResult
from pce_koopman_mpc.hopper import Hopper
from pce_koopman_mpc.hopper_pce import HopperPCE
from pce_koopman_mpc.hopper_open_loop import (HopperPCETrainingDynamics, build_hopper_koopman_model, generate_hopper_training_data, normalize_hopper_training_data)

TRAINING_DATASET_PATH = Path(__file__).resolve().parents[1] / "sim2_hopper/training_dataset.npz"
TRAINING_DATASET_VERSION = 2

def load_or_generate_training_data(
    model: KoopmanModel,
    transition: HopperPCETrainingDynamics,
    *,
    training_steps: int,
    trajectories: int,
    random_seed: int,
    dataset_path: Path = TRAINING_DATASET_PATH,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load or generate a matching physical-unit training dataset."""
    expected_metadata = {
        "version": TRAINING_DATASET_VERSION,
        "training_steps": training_steps,
        "trajectories": trajectories,
        "random_seed": random_seed,
        "thrust_noise_std": transition.pce.thrust_noise_std,
        "pitch_noise_std": transition.pce.pitch_noise_std,
        "yaw_noise_std": transition.pce.yaw_noise_std,
    }
    expected_samples = training_steps * trajectories
    if dataset_path.is_file():
        try:
            with np.load(dataset_path, allow_pickle=False) as dataset:
                metadata_matches = all(
                    key in dataset
                    and np.asarray(dataset[key]).shape == ()
                    and np.asarray(dataset[key]).item() == value
                    for key, value in expected_metadata.items()
                )
                if metadata_matches:
                    current = np.asarray(dataset["current"], dtype=float)
                    following = np.asarray(dataset["following"], dtype=float)
                    inputs = np.asarray(dataset["inputs"], dtype=float)
                    expected_state_shape = (model.delay_dim, expected_samples)
                    expected_input_shape = (model.nu, expected_samples)
                    if (
                        current.shape == expected_state_shape
                        and following.shape == expected_state_shape
                        and inputs.shape == expected_input_shape
                        and np.all(np.isfinite(current))
                        and np.all(np.isfinite(following))
                        and np.all(np.isfinite(inputs))
                    ):
                        print(f"Training dataset loaded: {dataset_path.resolve()}")
                        return current, following, inputs
        except (BadZipFile, EOFError, KeyError, OSError, ValueError):
            pass
        print("Cached training dataset is incompatible; regenerating it.")

    training_data = generate_hopper_training_data(
        transition,
        n_steps=training_steps,
        n_trajectories=trajectories,
        random_seed=random_seed,
    )
    dataset_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        dataset_path,
        current=training_data[0],
        following=training_data[1],
        inputs=training_data[2],
        **expected_metadata,
    )
    print(f"Training dataset saved: {dataset_path.resolve()}")
    return training_data


def train_koopman_model(
    hopper: Hopper,
    *,
    training_steps: int,
    trajectories: int,
    random_seed: int,
) -> tuple[KoopmanModel, BilinearEDMDResult]:
    """Load physical PCE data, batch-normalize it, and fit bilinear EDMD."""
    pce = HopperPCE(hopper)
    transition = HopperPCETrainingDynamics(pce)
    model = build_hopper_koopman_model(random_seed=random_seed)
    physical_data = load_or_generate_training_data(
        model,
        transition,
        training_steps=training_steps,
        trajectories=trajectories,
        random_seed=random_seed,
    )
    current, following, inputs = normalize_hopper_training_data(
        model, *physical_data
    )
    return model, model.fit_bilinear(current, following, inputs)

