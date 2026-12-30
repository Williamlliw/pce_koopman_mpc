"""Legacy non-paper demonstration; retains the original, stale example API."""
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pce_koopman_mpc.monte_carlo import Monte_Carlo_sim, make_linear_dynamics

# WARNING: This legacy demonstration is not used by the paper experiments
# and is stale relative to the current MC_initial and MC_ave signatures.
if __name__ == "__main__":
    from control import place
    # Example system parameters.
    n, m = 3, 1
    A = np.array([[0, 1, 0],
              [0, 0, 1],
              [-2, -5, -4]])   # Third-order state matrix.
    B = np.array([[0],
              [0.5],
              [1]])

    Q = np.diag([0.02, 0.02, 0.02])
    dt = 0.5

    N_traj = 5000
    T_sim  = 100

    mc = Monte_Carlo_sim(N_traj, n)
    mc.MC_initial(x0=np.array([5.0, 3.0, -2.]), x0_cov=None)

    dyn = make_linear_dynamics(A, B, Q = Q, dt=dt)

    poles = [1, -0.8+0.1j, -0.8-0.1j]
    # Closed-loop pole placement.
    K = place(A, B, poles)

    var = np.zeros((n, n))
    rec = np.zeros((T_sim + 1, n))
    for k in range(T_sim):
        # Propagate an EKF-style covariance for comparison.
        F = A - B @ K
        var = F @ var @ F.T + Q
        rec[k, :] = np.sqrt(np.diag(var))
        # Advance the empirical Monte Carlo ensemble.
        u = -K @ mc.state   # One feedback input per trajectory.
        mc.MC_dynamic(u, dyn)

    mean, var, std = mc.MC_ave()

    # Visualize the empirical and linearized uncertainty envelopes.
    import matplotlib.pyplot as plt
    t = np.arange(T_sim + 1)
    plt.figure(figsize=(6, 4))
    plt.plot(t, mean[0, :], label='x1 mean')
    plt.fill_between(t,
                     mean[0, :] - 3*std[0, :],
                     mean[0, :] + 3*std[0, :],
                     alpha=0.3)
    plt.fill_between(t,
                     mean[0, :] - 3*np.sqrt(rec[:, 0]),
                     mean[0, :] + 3*np.sqrt(rec[:, 0]),
                     alpha=0.2, label='EKF 99% CI', color='green')
    plt.plot(t, mean[1, :], label='x2 mean')
    plt.fill_between(t,
                     mean[1, :] - 3*std[1, :],
                     mean[1, :] + 3*std[1, :],
                     alpha=0.3)
    plt.xlabel('time step')
    plt.ylabel('state')
    plt.title('Monte-Carlo simulation (N={})'.format(N_traj))
    plt.legend()
    plt.grid(True)
    plt.show()
