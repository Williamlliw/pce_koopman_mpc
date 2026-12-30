"""State-only bilinear Koopman model and residual-noise baseline."""
from __future__ import annotations
import hashlib
import numpy as np
from pce_koopman_mpc.koopman import KoopmanModel
from pce_koopman_mpc.hopper import Hopper
from pce_koopman_mpc.hopper_open_loop import (HopperPCELift, STATE_LOWER_BOUND, STATE_UPPER_BOUND, INPUT_LOWER_BOUND, INPUT_UPPER_BOUND, inverse_physical_mass_observable)

def load_or_generate_sde_data(source_path, dataset_path):
    """Replay the PCE training design through the vectorized original SDE."""
    if source_path.resolve() == dataset_path.resolve():
        raise ValueError("SDE cache must be different from the PCE source cache")
    digest = hashlib.sha256()
    with source_path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    with np.load(source_path, allow_pickle=False) as source:
        steps = int(source["training_steps"])
        trajectories = int(source["trajectories"])
        seed = int(source["random_seed"])
        count = steps * trajectories
        if steps < 1 or trajectories < 1:
            raise ValueError("Source training dimensions must be positive")
        if source["current"].shape != (17, count):
            raise ValueError("Expected the stage-2 17-D PCE training cache")
        initial = np.array(source["current"][:9, :trajectories], copy=True)
        inputs = np.array(source["inputs"], dtype=float, copy=True)
        noise = {name: float(source[name]) for name in
                 ("thrust_noise_std", "pitch_noise_std", "yaw_noise_std")}
    if inputs.shape != (3, count) or not np.isfinite(inputs).all() or not np.isfinite(initial).all():
        raise ValueError("Invalid source initial states or inputs")
    # sim_blnr.py uses hopper's default sampling period (0.05 s).
    defaults = Hopper()
    plant = Hopper(sample_time=defaults.sample_time,
                   final_time=steps * defaults.sample_time, random_seed=seed, **noise)
    metadata = dict(version=1, data_kind="direct_hopper_sde",
                    source_sha256=digest.hexdigest(), training_steps=steps,
                    trajectories=trajectories, random_seed=seed,
                    sample_time=plant.sample_time, **noise)
    for name in ("initial_mass", "specific_impulse", "lunar_gravity",
                 "earth_gravity", "attitude_time_constant"):
        metadata[name] = getattr(plant, name)
    # Historical caches retain this legacy data_kind; their arrays and hashes stay unchanged.
    if dataset_path.exists():
        with np.load(dataset_path, allow_pickle=False) as cached:
            if not all(key in cached and cached[key].shape == ()
                       and (cached[key].item() == value or
                        (key == "data_kind" and cached[key].item() == "direct_rocket_sde"))
                       for key, value in metadata.items()):
                raise ValueError("SDE cache metadata mismatch; choose a new --dataset path")
            data = tuple(np.array(cached[key], dtype=float, copy=True)
                         for key in ("current", "following", "inputs"))
        if (data[0].shape != (9, count) or data[1].shape != (9, count)
                or data[2].shape != (3, count)
                or not all(np.isfinite(a).all() for a in data)
                or not np.array_equal(data[0][:, :trajectories], initial)
                or not np.array_equal(data[2], inputs)):
            raise ValueError("SDE cache arrays do not match the source training design")
        print(f"Direct SDE cache loaded: {dataset_path}", flush=True)
        return (*data, seed)
    current = np.empty((9, count))
    following = np.empty_like(current)
    state = initial.copy()
    plant.reset_rng(seed)
    for step in range(steps):
        block = slice(step * trajectories, (step + 1) * trajectories)
        current[:, block] = state
        state = plant.dynamics(state, inputs[:, block])
        if not np.isfinite(state).all():
            raise ValueError(f"Nonfinite SDE state at training step {step + 1}")
        following[:, block] = state
    dataset_path.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation prevents overwriting a cache created by another process.
    with dataset_path.open("xb") as stream:
        np.savez_compressed(stream, current=current, following=following,
                            inputs=inputs, **metadata)
    print(f"Direct SDE cache saved: {dataset_path}; {trajectories} x {steps} = {count} transitions", flush=True)
    return current, following, inputs, seed


class MeanLift:
    """Reuse original centers, omitting all standard-deviation observables."""

    def __init__(self, seed):
        self.centers = HopperPCELift(random_seed=seed)

    def __call__(self, model, state):
        return np.vstack((
            state,
            model.rbf(state[3:6], self.centers.velocity_centers),
            model.rbf(state[7:9], self.centers.attitude_centers),
            model.rbf(state[6:7], self.centers.mass_centers),
            inverse_physical_mass_observable(model, state),
            np.ones((1, state.shape[1])),
        ))


def build_mean_model(seed):
    return KoopmanModel(
        nx=9, ny=9, nu=3, n_rbf=80, n_lift=91,
        rbf_type="thinplate", nd=0, random_seed=seed,
        state_range=(-1., 1.), input_range=(-1., 1.),
        physical_state_range=(STATE_LOWER_BOUND[:9], STATE_UPPER_BOUND[:9]),
        physical_input_range=(INPUT_LOWER_BOUND, INPUT_UPPER_BOUND),
        state_passthrough_indices=(7, 8), input_passthrough_indices=(1, 2),
        lift_fun=MeanLift(seed),
    )


def local_jacobians(learned, z, u):
    # f(z,u)=Az+Bu+sum H_j z[:-1] u_j; differentiate BOTH arguments.
    jac_a = learned.A.copy()
    jac_a[:, :-1] += sum(h * uj for h, uj in zip(learned.H, u))
    jac_b = learned.B + np.column_stack([h @ z[:-1] for h in learned.H])
    return jac_a, jac_b


def residual_statistics(model, learned, x, y, u):
    """Merge centered block moments without storing all lifted residuals."""
    count = 0
    mean = np.zeros(model.n_lift)
    scatter = np.zeros((model.n_lift, model.n_lift))
    constant_max = 0.0
    for start in range(0, x.shape[1], 8192):
        block = slice(start, start + 8192)
        z = model.lift(x[:, block])
        prediction = learned.A @ z + learned.B @ u[:, block]
        for j, h in enumerate(learned.H):
            prediction += (h @ z[:-1]) * u[j:j+1, block]
        residual = model.lift(y[:, block]) - prediction
        size = residual.shape[1]
        block_mean = residual.mean(axis=1)
        centered = residual - block_mean[:, None]
        delta = block_mean - mean
        scatter += centered @ centered.T + np.outer(delta, delta) * count * size / (count + size)
        mean += delta * size / (count + size)
        count += size
        constant_max = max(constant_max, float(np.max(np.abs(residual[-1]))))
    if count < 2:
        raise ValueError("Covariance requires at least two training samples")
    return mean, scatter / (count - 1), constant_max

