"""Render inspectable PDF previews when MATLAB batch startup is unavailable."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.io import loadmat

HERE = Path(__file__).resolve().parent
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman"],
                     "font.size": 8, "axes.linewidth": 0.65,
                     "pdf.fonttype": 42})

d = loadmat(HERE / "02_hopper_open_loop/hopper_std_comparison.mat")
t = d["time"].ravel()
tm = d["bilinear_mc_time"].ravel()
fig, axs = plt.subplots(3, 3, figsize=(7.25, 4.9), layout="constrained")
axs[2, 2].set_visible(False)
positions = [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2), (2, 0), (2, 1)]
labels = [r"$\sigma_{x_1}$", r"$\sigma_{x_2}$", r"$\sigma_{x_3}$",
          r"$\sigma_{v_1}$", r"$\sigma_{v_2}$", r"$\sigma_{v_3}$",
          r"$\sigma_{\phi}$", r"$\sigma_{\psi}$"]
for k, (r, c) in enumerate(positions):
    ax = axs[r, c]
    j = [0, 1, 2, 3, 4, 5, 7, 8][k]
    ax.plot(t, d["true_std"][:, j], color="#262626", lw=1.1, label="SDE MC")
    ax.plot(t, d["pce_koopman_std"][:, j], "--", color="#0072bd", lw=1.1, label="PCE–Koopman")
    ax.plot(tm, d["bilinear_mc_std"][:, j], ":", color="#a50f15", lw=1.3, label="Residual Koopman MC")
    ax.set_ylabel(labels[k] + " (" + (["m"] * 3 + ["m/s"] * 3 + ["rad"] * 2)[k] + ")")
    if r == 2:
        ax.set_xlabel("Time (s)")
    ax.grid(alpha=.15)
fig.legend(*axs[0, 0].get_legend_handles_labels(), loc="upper center", ncol=3, frameon=False)
fig.savefig(HERE / "02_hopper_open_loop/hopper_std_comparison.pdf")
plt.close(fig)

d = loadmat(HERE / "01_vdp/vdp_marginal_comparison.mat")
t = d["time"].ravel()
fig, axs = plt.subplots(2, 2, figsize=(7.25, 3.9), layout="constrained")
labels = [r"$\mu_{x_1}$", r"$\sigma_{x_1}$", r"$\mu_{x_2}$", r"$\sigma_{x_2}$"]
curves = [("sde_mc", "SDE MC", "#262626", "-"),
          ("pce", "PCE", "#19994d", "--"),
          ("pce_koopman", "PCE–Koopman", "#0072bd", ":"),
          ("residual_koopman_mc", "Residual Koopman MC", "#a50f15", "-.")]
for j, ax in enumerate(axs.flat):
    for key, name, color, style in curves:
        ax.plot(t, d[key][:, j], style, color=color, lw=1.1, label=name)
    ax.set_ylabel(labels[j])
    if j >= 2:
        ax.set_xlabel("Time (s)")
    ax.grid(alpha=.15)
fig.legend(*axs[0, 0].get_legend_handles_labels(), loc="upper center", ncol=4, frameon=False)
fig.savefig(HERE / "01_vdp/vdp_marginal_comparison.pdf")
plt.close(fig)
