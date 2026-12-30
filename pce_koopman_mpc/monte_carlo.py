import numpy as np

class Monte_Carlo_sim:
    """Vectorized Monte Carlo simulator for discrete stochastic dynamics.

    Parameters
    ----------
    N : int
        Number of trajectories stored in parallel.
    n : int
        State dimension.

    Notes
    -----
    States use shape ``(n, N)``: variables are rows and trajectories are
    columns.
    """
    def __init__(self, N: int, n: int):
        self.N = N
        self.n = n
        # Store the current ensemble as columns, shape (n, N).
        self.state = np.empty((n, N))
        self.history = []

    # Initialize the N Monte Carlo trajectories.
    def MC_initial(self, x0=None, x0_cov=None):
        if x0 is None:
            x0_mean = np.zeros(self.n)
        else:
            x0_mean = np.zeros(self.n)
            x0_mean[:len(x0)] = x0.flatten()

        if x0_cov is None:
            # Replicate a deterministic initial state across all trajectories.
            self.state = np.tile(x0_mean.reshape(-1, 1), (1, self.N))
        else:
            # Draw random initial states and transpose them to shape (n, N).
            self.state = np.random.multivariate_normal(
                x0_mean, x0_cov, size=self.N).T   # (N,n) -> (n,N)

        self.history = [self.state.copy()]

    # Advance the complete ensemble by one discrete-time step.
    def MC_dynamic(self, u, dynamic_fn):
        # The supplied dynamics must accept vectorized states with shape (n, N).
        self.state = dynamic_fn(self.state, u)
        self.history.append(self.state.copy())

    # Compute ensemble statistics at every recorded time.
    def MC_ave(self):
        
        """Return ensemble moments for the recorded trajectory history.

        Returns
        -------
        mean : ndarray, shape (n, T)
            Ensemble mean at each recorded time.
        var : ndarray, shape (n, T)
            Unbiased sample variance at each recorded time.
        std : ndarray, shape (n, T)
            Ensemble standard deviation ``sqrt(var)``.
        """
		
        hist = np.array(self.history)  # (T, n, N)
        T, n, N = hist.shape
		
		# Compute statistics across the trajectory axis.
        mean = hist.mean(axis=2)       # (T, n)
        var  = hist.var(axis=2, ddof=1)  # (T, n)
        std_err = np.sqrt(var)      # Standard deviation of the ensemble, not the standard error of its mean.
		
        return mean.T, var.T, std_err.T


# ------------------------------------------------------------------
# Example factory for a stochastic discrete-time linear system.
# x_{k+1} = A x_k + B u_k + w_k,  w_k ~ N(0,Q)
# ------------------------------------------------------------------
def make_linear_dynamics(A, B, Q=None, dt=1.0):
    """Create vectorized discrete linear dynamics with optional Gaussian noise.

    ``dt`` is retained for API compatibility but is not used because ``A``
    and ``B`` are already interpreted as discrete-time matrices.
    """
    def dynamic_fn(x, u):
        # Accept one shared input vector or one input per trajectory.
        u = np.asarray(u)
        if u.ndim == 1:
            u = u.reshape(-1, 1)          # A column input broadcasts across trajectories.
        # Generate one process-noise sample per trajectory.
        if Q is None:
            noise = 0
        else:
            noise = np.random.multivariate_normal(
                np.zeros(Q.shape[0]), Q, size=x.shape[1]).T   # (n,N)
        # Matrix multiplication preserves the ensemble-column convention.
        return A @ x + B @ u + noise
    return dynamic_fn


