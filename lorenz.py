"""
lorenz.py — core numerics for the Lorenz system.

    dx/dt = sigma (y - x)
    dy/dt = x (rho - z) - y
    dz/dt = x y - beta z

Everything is vectorised: a state array of shape (..., 3) evolves many
trajectories (or many parameter values) at once, which is what makes the
bifurcation diagram and the ensemble animation cheap.
"""
from __future__ import annotations

import numpy as np

SIGMA, RHO, BETA = 10.0, 28.0, 8.0 / 3.0


# ----------------------------------------------------------------------------
# Vector field, Jacobian, fixed points
# ----------------------------------------------------------------------------
def rhs(s, sigma=SIGMA, rho=RHO, beta=BETA):
    """Lorenz vector field. s has shape (..., 3); rho may broadcast over '...'."""
    x, y, z = s[..., 0], s[..., 1], s[..., 2]
    return np.stack((sigma * (y - x), x * (rho - z) - y, x * y - beta * z), axis=-1)


def jacobian(s, sigma=SIGMA, rho=RHO, beta=BETA):
    """Jacobian matrix of the flow at s, shape (..., 3, 3)."""
    x, y, z = s[..., 0], s[..., 1], s[..., 2]
    rho = np.broadcast_to(rho, x.shape)
    J = np.zeros(x.shape + (3, 3))
    J[..., 0, 0], J[..., 0, 1] = -sigma, sigma
    J[..., 1, 0], J[..., 1, 1], J[..., 1, 2] = rho - z, -1.0, -x
    J[..., 2, 0], J[..., 2, 1], J[..., 2, 2] = y, x, -beta
    return J


def fixed_points(sigma=SIGMA, rho=RHO, beta=BETA):
    """Origin, plus C+ and C- when rho > 1."""
    pts = [np.zeros(3)]
    if rho > 1:
        c = np.sqrt(beta * (rho - 1))
        pts += [np.array([c, c, rho - 1]), np.array([-c, -c, rho - 1])]
    return pts


def hopf_rho(sigma=SIGMA, beta=BETA):
    """Subcritical Hopf point where C± lose stability (requires sigma > beta + 1)."""
    return sigma * (sigma + beta + 3) / (sigma - beta - 1)


# ----------------------------------------------------------------------------
# Integrators
# ----------------------------------------------------------------------------
def rk4_step(s, dt, **p):
    k1 = rhs(s, **p)
    k2 = rhs(s + 0.5 * dt * k1, **p)
    k3 = rhs(s + 0.5 * dt * k2, **p)
    k4 = rhs(s + dt * k3, **p)
    return s + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)


def integrate(s0, t_max, dt=0.01, transient=0.0, **p):
    """Fixed-step RK4. Returns (t, traj) with traj shape (n_steps+1, ..., 3)."""
    s = np.asarray(s0, dtype=float)
    for _ in range(int(round(transient / dt))):
        s = rk4_step(s, dt, **p)
    n = int(round(t_max / dt))
    out = np.empty((n + 1,) + s.shape)
    out[0] = s
    for i in range(n):
        s = rk4_step(s, dt, **p)
        out[i + 1] = s
    return np.linspace(0, n * dt, n + 1), out


# ----------------------------------------------------------------------------
# Lyapunov exponents (Benettin et al. 1980 / Shimada–Nagashima 1979)
# ----------------------------------------------------------------------------
def _augmented_rhs(s, Q, **p):
    """Flow plus variational equation dQ/dt = J(s) Q."""
    return rhs(s, **p), jacobian(s, **p) @ Q


def lyapunov_spectrum(s0, t_max=500.0, dt=0.01, transient=50.0,
                      renorm_every=10, record=True, **p):
    """
    Full Lyapunov spectrum by integrating the tangent dynamics with RK4 and
    re-orthonormalising (QR) every `renorm_every` steps.

    Works vectorised: s0 of shape (..., 3) gives spectra of shape (..., 3).
    Returns (lambdas, history_t, history_lambdas) — history is the running
    estimate, useful to show convergence.
    """
    s = np.asarray(s0, dtype=float)
    _, tr = integrate(s, 0, dt, transient=transient, **p)
    s = tr[-1]
    Q = np.broadcast_to(np.eye(3), s.shape[:-1] + (3, 3)).copy()
    log_sum = np.zeros(s.shape[:-1] + (3,))
    n = int(round(t_max / dt))
    hist_t, hist_l = [], []
    for i in range(1, n + 1):
        # RK4 on the coupled (s, Q) system
        k1s, k1Q = _augmented_rhs(s, Q, **p)
        k2s, k2Q = _augmented_rhs(s + 0.5 * dt * k1s, Q + 0.5 * dt * k1Q, **p)
        k3s, k3Q = _augmented_rhs(s + 0.5 * dt * k2s, Q + 0.5 * dt * k2Q, **p)
        k4s, k4Q = _augmented_rhs(s + dt * k3s, Q + dt * k3Q, **p)
        s = s + dt / 6 * (k1s + 2 * k2s + 2 * k3s + k4s)
        Q = Q + dt / 6 * (k1Q + 2 * k2Q + 2 * k3Q + k4Q)
        if i % renorm_every == 0:
            Q, R = np.linalg.qr(Q)
            d = np.diagonal(R, axis1=-2, axis2=-1)
            Q = Q * np.sign(d)[..., None, :]          # keep orientation
            log_sum += np.log(np.abs(d))
            if record:
                hist_t.append(i * dt)
                hist_l.append(log_sum / (i * dt))
    return log_sum / (n * dt), np.array(hist_t), np.array(hist_l)


def kaplan_yorke_dimension(lams):
    """Lyapunov (Kaplan–Yorke) dimension from a sorted spectrum."""
    lams = np.sort(lams)[::-1]
    c = np.cumsum(lams)
    k = np.max(np.where(c >= 0)[0]) + 1 if np.any(c >= 0) else 0
    if k == len(lams):
        return float(k)
    return k + c[k - 1] / abs(lams[k])


# ----------------------------------------------------------------------------
# Sensitivity to initial conditions
# ----------------------------------------------------------------------------
def separation(s0, delta=1e-8, t_max=40.0, dt=0.005, **p):
    """Integrate two trajectories delta apart; return t, both, and |difference|."""
    a = np.asarray(s0, float)
    b = a + np.array([delta, 0, 0])
    t, tr = integrate(np.stack([a, b]), t_max, dt, **p)
    d = np.linalg.norm(tr[:, 0] - tr[:, 1], axis=-1)
    return t, tr[:, 0], tr[:, 1], d


# ----------------------------------------------------------------------------
# Local maxima of z — used for the Lorenz map and the bifurcation diagram
# ----------------------------------------------------------------------------
def z_maxima(z):
    """Local maxima along axis 0 (time), with parabolic sub-step refinement.
    Returns a list of 1-D arrays, one per trailing index."""
    z = np.asarray(z)
    z2 = z.reshape(z.shape[0], -1)
    out = []
    for col in z2.T:
        i = np.where((col[1:-1] > col[:-2]) & (col[1:-1] >= col[2:]))[0] + 1
        a, b, c = col[i - 1], col[i], col[i + 1]
        den = a - 2 * b + c
        with np.errstate(divide="ignore", invalid="ignore"):
            peak = np.where(den != 0, b - 0.125 * (a - c) ** 2 / den, b)
        out.append(peak)
    return out
