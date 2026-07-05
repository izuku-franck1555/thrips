"""ExDet NT2 (multivariate novelty) computation — Mesgaran et al. 2014.

NT2 measures multivariate novelty as the squared Mahalanobis distance of a
projection point from the training centroid, normalized by the maximum
squared Mahalanobis distance within the training set.  Pixels outside the
univariate training range (NT1 novelty) receive NT2 = 0 because multivariate
novelty is dominated by the simpler condition.

Reference: Mesgaran MB et al. 2014 Global Ecology and Biogeography 23:1262-1273.
"""

from __future__ import annotations

import numpy as np


def nt1_novel_mask(training: np.ndarray, projection: np.ndarray) -> np.ndarray:
    """Return True where any variable is outside the training univariate range.

    Parameters
    ----------
    training   : (n, p) array of training environment values
    projection : (N, p) array of projection environment values

    Returns
    -------
    (N,) boolean array; True = NT1 novelty (at least one variable out of range)
    """
    t_min = training.min(axis=0)
    t_max = training.max(axis=0)
    below = np.any(projection < t_min[np.newaxis, :], axis=1)
    above = np.any(projection > t_max[np.newaxis, :], axis=1)
    return below | above


def compute_nt2(
    training: np.ndarray,
    projection: np.ndarray,
) -> tuple[np.ndarray, float, float]:
    """Compute NT2 per projection row (Mesgaran et al. 2014).

    Parameters
    ----------
    training   : (n, p) float64 training environment matrix
    projection : (N, p) float64 projection environment matrix

    Returns
    -------
    nt2      : (N,) float32 — NT2 value per pixel; 0.0 for NT1-novel pixels
    cond     : float — condition number of training covariance (singularity indicator)
    md2_max  : float — max squared Mahalanobis distance within training set

    Raises
    ------
    numpy.linalg.LinAlgError if covariance is singular (caller should stop-and-ask)
    """
    training = np.asarray(training, dtype=np.float64)
    projection = np.asarray(projection, dtype=np.float64)

    centroid = training.mean(axis=0)
    cov = np.cov(training.T)
    if cov.ndim == 0:
        cov = cov.reshape(1, 1)

    cond = float(np.linalg.cond(cov))
    cov_inv = np.linalg.inv(cov)

    d_train = training - centroid
    md2_train = np.einsum("ij,jk,ik->i", d_train, cov_inv, d_train)
    md2_max = float(md2_train.max())

    d_proj = projection - centroid
    md2_proj = np.einsum("ij,jk,ik->i", d_proj, cov_inv, d_proj)
    nt2 = (md2_proj / md2_max).astype(np.float32)

    nt2[nt1_novel_mask(training, projection)] = 0.0

    return nt2, cond, md2_max
