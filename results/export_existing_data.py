"""Export the exact saved data behind the two paper PNGs to MATLAB files."""
from pathlib import Path

import numpy as np
from scipy.io import savemat


ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent

with np.load(OUT / "01_vdp/raw/results.npz") as d:
    savemat(OUT / "01_vdp/vdp_marginal_comparison.mat", {
        "time": d["times"], "sde_mc": d["mc"][:, :4],
        "pce": d["pce"][:, :4], "pce_koopman": d["joint_rollout"][:, :4],
        "residual_koopman_mc": d["residual_koopman_mc"][:, :4],
    })

with np.load(OUT / "02_hopper_open_loop/raw/three_way_comparison.npz") as d:
    savemat(OUT / "02_hopper_open_loop/hopper_std_comparison.mat", {
        "time": d["time"], "true_std": d["true_std"],
        "pce_koopman_std": d["pce_koopman_std"],
        "bilinear_mc_std": d["bilinear_mc_std"],
        "bilinear_mc_time": d["bilinear_mc_time"],
    })
