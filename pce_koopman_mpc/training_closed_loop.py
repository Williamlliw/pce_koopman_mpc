"""Reusable sim3_mpc training with the original independent configuration."""
from __future__ import annotations
from pathlib import Path
from zipfile import BadZipFile
import numpy as np
from pce_koopman_mpc.koopman import KoopmanModel, BilinearEDMDResult
from pce_koopman_mpc.hopper import Hopper
from pce_koopman_mpc.hopper_pce import HopperPCE
from pce_koopman_mpc.hopper_closed_loop import (HopperPCETrainingDynamics, build_hopper_koopman_model, generate_hopper_training_data, normalize_hopper_training_data)

TRAINING_DATASET_PATH = Path(__file__).resolve().parents[1] / "sim3_mpc/training_dataset.npz"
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
    """Load a matching local physical-unit dataset or regenerate it."""
    expected_metadata = {
        "version": TRAINING_DATASET_VERSION,
        "training_steps": int(training_steps),
        "trajectories": int(trajectories),
        "random_seed": int(random_seed),
        "thrust_noise_std": transition.pce.thrust_noise_std,
        "pitch_noise_std": transition.pce.pitch_noise_std,
        "yaw_noise_std": transition.pce.yaw_noise_std,
    }
    expected_samples = int(training_steps) * int(trajectories)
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
                    if (
                        current.shape == (model.delay_dim, expected_samples)
                        and following.shape == (model.delay_dim, expected_samples)
                        and inputs.shape == (model.nu, expected_samples)
                        and np.all(np.isfinite(current))
                        and np.all(np.isfinite(following))
                        and np.all(np.isfinite(inputs))
                    ):
                        print(f"Training dataset loaded: {dataset_path.resolve()}")
                        return current, following, inputs
        except (BadZipFile, EOFError, KeyError, OSError, ValueError):
            pass
        print("Cached MPC training dataset is incompatible; regenerating it.")

    training_data = generate_hopper_training_data(
        transition,
        n_steps=int(training_steps),
        n_trajectories=int(trajectories),
        random_seed=int(random_seed),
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
    training_hopper: Hopper,
    *,
    training_steps: int,
    trajectories: int,
    random_seed: int,
    dataset_path: Path = TRAINING_DATASET_PATH,
) -> tuple[KoopmanModel, BilinearEDMDResult]:
    """Fit the independent stage-3 copy of the completed bilinear model."""
    transition = HopperPCETrainingDynamics(HopperPCE(training_hopper))
    model = build_hopper_koopman_model(random_seed=random_seed)
    physical_data = load_or_generate_training_data(
        model,
        transition,
        training_steps=training_steps,
        trajectories=trajectories,
        random_seed=random_seed,
        dataset_path=dataset_path,
    )
    normalized_data = normalize_hopper_training_data(model, *physical_data)
    return model, model.fit_bilinear(*normalized_data)

