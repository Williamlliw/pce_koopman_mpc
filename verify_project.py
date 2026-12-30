"""Protected-data checks and three-step paired closed-loop smoke test.

Run with the project's mpc_20250501 interpreter from the repository root.
No published results or training caches are overwritten.
"""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
import ast
import hashlib
import importlib
import json
import os

os.environ.setdefault('MPLBACKEND', 'Agg')
import numpy as np
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parent


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def verify_protected_files(manifest):
    missing_optional = []
    for item in manifest['protected_files']:
        path = ROOT / item['path']
        if item.get('optional_in_release', False) and not path.exists():
            missing_optional.append(item['path'])
            continue
        assert sha256(path) == item['sha256'], item['path']
    return missing_optional


def main():
    manifest = json.loads((ROOT / 'STRUCTURE_MANIFEST.json').read_text(encoding='utf8'))
    for missing in verify_protected_files(manifest):
        print(f'Local-only historical data omitted from this release: {missing}', flush=True)
    for path in ROOT.rglob('*.py'):
        if path.relative_to(ROOT).parts[0] in {'ast_paper', 'algorithm', '.git'}:
            continue
        ast.parse(path.read_text(encoding='utf-8-sig'), filename=str(path))
        if path.name != 'verify_project.py':
            if path.parent.name == 'results':
                continue  # These scripts intentionally write exports on import.
            module = '.'.join(path.relative_to(ROOT).with_suffix('').parts)
            importlib.import_module(module)
    print('Moved data hashes, Python syntax and imports: PASS', flush=True)

    vdp = ROOT / 'results/01_vdp'
    hopper = ROOT / 'results/02_hopper_open_loop'
    for source, matfile, arrays in [
        (vdp/'raw/results.npz', vdp/'vdp_marginal_comparison.mat',
         {'time':'times','sde_mc':'mc','pce':'pce','pce_koopman':'joint_rollout','residual_koopman_mc':'residual_koopman_mc'}),
        (hopper/'raw/three_way_comparison.npz', hopper/'hopper_std_comparison.mat',
         {'time':'time','true_std':'true_std','pce_koopman_std':'pce_koopman_std','bilinear_mc_std':'bilinear_mc_std','bilinear_mc_time':'bilinear_mc_time'}),
    ]:
        m = loadmat(matfile)
        with np.load(source) as data:
            for name, key in arrays.items():
                a, b = m[name], data[key]
                if source.parent.parent == vdp and b.ndim == 2:
                    b = b[:, :4]
                np.testing.assert_array_equal(a.squeeze(), b.squeeze())
    from pce_koopman_mpc.vdp.quadratic_pce import QuadraticVanDerPolPCE
    from sim1_vdp.run_pce_koopman import MU, NOISE_STD, DT, TEST_INITIAL
    predicted = QuadraticVanDerPolPCE(MU, NOISE_STD, DT).simulate_with_covariance(np.array([TEST_INITIAL]), 3)[0]
    with np.load(vdp/'raw/results.npz') as saved:
        np.testing.assert_allclose(predicted, saved['pce_variance'][:4], atol=1e-14)
    print('MATLAB data versus raw arrays and 3-step VDP PCE: PASS', flush=True)

    from sim3_mpc import run_monte_carlo as mc
    from sim3_mpc.single_trial import run_single_trial
    from pce_koopman_mpc.environment import HopperEnvironment
    from pce_koopman_mpc.koopman_adapter import KoopmanControllerAdapter
    from baselines.pce_nmpc_controller import PceNmpcController
    from pce_koopman_mpc.training_closed_loop import train_koopman_model
    model, learned = train_koopman_model(mc.build_plant(max_time=15, seed=42), training_steps=300, trajectories=1000, random_seed=42)
    from sim2_hopper.sim_blnr import train_koopman_model as train_open_loop, simulate_comparison
    from pce_koopman_mpc.hopper import Hopper
    open_model, open_learned = train_open_loop(Hopper(final_time=15, random_seed=42), training_steps=300, trajectories=1000, random_seed=42)
    open_result = simulate_comparison(Hopper(final_time=0.15, monte_carlo_samples=1000, random_seed=42), open_model, open_learned,
                                     samples=1000, random_seed=42, simulation_time=0.15)
    assert all(np.isfinite(a).all() for a in open_result)
    assert open_result[1].shape == (17, 4)
    print('Hopper open-loop Koopman/PCE/1000-sample MC three steps: PASS', flush=True)
    disturbances = np.random.default_rng(42).standard_normal((3, 3))
    for kind in ['koopman', 'pce_nmpc']:
        plant = mc.build_plant(max_time=0.15, seed=42)
        controller = (KoopmanControllerAdapter(model, learned, plant, horizon=40)
                      if kind == 'koopman' else PceNmpcController(mc.build_plant(max_time=2, seed=42), horizon=40))
        result = run_single_trial(HopperEnvironment(plant), controller,
            initial_state=mc.initial_state(), process_standard_normals=disturbances,
            trial_id=0, seed=42, previous_control=np.array([729., np.pi/2, 0.]),
            stop_on_position_tolerance=False, algorithm=kind)
        assert result.commanded_inputs.shape[0] == 3, (kind, result.failure_reason, result.commanded_inputs.shape)
        assert np.isfinite(result.true_states).all()
        assert result.failure_reason is None, result.failure_reason
        print(kind, 'three closed-loop steps: PASS', flush=True)

    # Exercise the actual MC worker in spawned processes and the MATLAB exporter.
    # Training size, controller horizon, weights and solvers retain paper values.
    with ProcessPoolExecutor(max_workers=2, initializer=configure_smoke_worker) as executor:
        pairs = list(executor.map(mc.simulate_one_trial, range(2)))
    for pair in pairs:
        assert not pair.exception, pair.exception
        for result in (pair.koopman, pair.pce_nmpc):
            assert result is not None and result.failure_reason is None, result
            assert result.commanded_inputs.shape == (3, 3)
            assert np.isfinite(result.true_states).all()
        np.testing.assert_array_equal(pair.koopman.process_standard_normals,
                                      pair.pce_nmpc.process_standard_normals)
    output = (ROOT / 'results/03_hopper_closed_loop' /
              ('validation_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f')) /
              mc.MAT_FILENAME)
    original_time = mc.MAX_SIMULATION_TIME_S
    try:
        mc.MAX_SIMULATION_TIME_S = 0.15
        mc.save_mat_results(pairs, output)
    finally:
        mc.MAX_SIMULATION_TIME_S = original_time
    exported = loadmat(output)
    for prefix in ('pce_koopman_mpc', 'pce_nmpc'):
        assert exported[f'{prefix}_position'].shape == (2, 4, 3)
        assert exported[f'{prefix}_commanded_thrust'].shape == (2, 3)
        assert np.isfinite(exported[f'{prefix}_position']).all()
    assert exported['failure_count'].item() == 0
    print('Two paired MC trials / three steps, two workers and MAT export: PASS', flush=True)
    print(f'Smoke-test output: {output}', flush=True)
    verify_protected_files(manifest)
    print('Original results and cache hashes after validation: PASS', flush=True)


def configure_smoke_worker():
    """Limit the worker runtime without changing the production configuration."""
    from sim3_mpc import run_monte_carlo as mc
    mc.MAX_SIMULATION_TIME_S = 0.15


if __name__ == '__main__':
    main()
