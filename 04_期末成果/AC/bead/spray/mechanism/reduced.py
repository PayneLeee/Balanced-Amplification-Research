"""Exact projected dynamics for the project's constant-plus-cosine BA kernel.

Five recurrent scalars suffice for the displacement readout: three moments
of D = E - 1.05 I and the two directional moments of E. This keeps all
directional input channels and evaluates their nonlinearities at both
midpoint stages. It does not reconstruct the individual cell activities.
"""
import numpy as np


def reduced(u, tau=.6, cap=10.):
    """Return displacements from frame-by-direction drives, using 50 ms frames."""
    u = np.asarray(u, dtype=np.float64)
    if u.ndim != 2 or u.shape[1] < 1 or tau <= 0 or cap < 0:
        raise ValueError("Use a frame-by-direction matrix, positive tau and nonnegative cap")
    frames, n = u.shape
    theta = np.arange(n) * 2 * np.pi / n
    basis = np.stack((np.ones(n), np.cos(theta), np.sin(theta)), axis=1)
    project = basis / n
    kernel = basis * np.array([8., 6.4, 6.4])
    state = np.zeros(5)
    output = np.empty((frames, 2))
    step = .05 / 20 / tau
    gain = 3.0344818955335735

    def rhs(s, drive):
        feedback = kernel @ s[:3]
        e = np.clip(feedback + drive, 0., cap)
        i = np.clip(feedback + .25 * drive, 0., cap)
        target = np.empty(5)
        target[:3] = (e - 1.05 * i) @ project
        target[3:] = e @ project[:, 1:]
        return target - s

    for f, drive in enumerate(u):
        for _ in range(20):
            mid = state + .5 * step * rhs(state, drive)
            state += step * rhs(mid, drive)
        output[f] = state[3:] * (4. / gain)
    return output
