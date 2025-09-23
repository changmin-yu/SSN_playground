import numpy as np

import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse


def plot_cov_ellipse(
    u_mean: np.ndarray, 
    u_cov: np.ndarray, 
    n_std: float = 2.0, 
    ax=None,
    facecolor="none", 
    edgecolor="k", 
    linewidth=2.0, 
    zorder=3, 
    label=None, 
):
    """
    Draw an ellipse whose semi-axes are n_std * sqrt(eigvals) (principal axes of Cov).
    """
    if ax is None:
        ax = plt.gca()
    # symmetric safeguard
    S = 0.5 * (u_cov + u_cov.T)
    vals, vecs = np.linalg.eigh(S)
    vals = np.maximum(vals, 1e-15)
    order = np.argsort(vals)[::-1]
    vals, vecs = vals[order], vecs[:, order]
    angle = np.degrees(np.arctan2(vecs[1, 0], vecs[0, 0]))
    width, height = 2.0 * n_std * np.sqrt(vals)   # diameters

    ell = Ellipse(xy=u_mean, width=width, height=height, angle=angle,
                  facecolor=facecolor, edgecolor=edgecolor, linewidth=linewidth,
                  zorder=zorder, label=label)
    ax.add_patch(ell)
    ax.plot(u_mean[0], u_mean[1], "o", color=edgecolor, zorder=zorder+1)
    return ell
