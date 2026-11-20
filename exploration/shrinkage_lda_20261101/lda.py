"""Outcome-weighted shared-covariance Gaussian success predictors."""
import numpy as np
from scipy.linalg import eigh
from sklearn.preprocessing import StandardScaler

from predictor.model import SuccessPredictor


def fit_lda_path(features, successes, attempts, alphas):
    """Fit a shrinkage path from one training-only covariance decomposition.

    A question contributes c/n mass to success and 1-c/n to failure.
    Thus repeats improve outcome estimates without increasing question weight.
    Covariance normalization matches maximum-likelihood Gaussian LDA.
    """
    x = np.asarray(features, dtype=np.float32)
    c, n = np.asarray(successes, dtype=float), np.asarray(attempts, dtype=float)
    grid = np.asarray(alphas, dtype=float)
    if (x.ndim != 2 or min(x.shape, default=0) == 0
            or c.shape != (len(x),) or n.shape != c.shape
            or not np.isfinite(x).all() or not np.isfinite(np.r_[c, n]).all()
            or (n <= 0).any() or (c < 0).any() or (c > n).any()
            or (c != np.floor(c)).any() or (n != np.floor(n)).any()
            or grid.ndim != 1 or not len(grid) or not np.isfinite(grid).all()
            or (grid <= 0).any() or (grid > 1).any()
            or len(np.unique(grid)) != len(grid)):
        raise ValueError("Invalid features, counts, or shrinkage values in (0, 1].")
    y = c / n
    if y.sum() == 0 or (1 - y).sum() == 0:
        raise ValueError("Training must include both successful and failed answers.")

    scaler = StandardScaler().fit(x)
    # Match the baseline's float32 StandardScaler rounding, then accumulate in float64.
    z = scaler.transform(x).astype(np.float64)
    prior = float(y.mean())
    mu1 = y @ z / y.sum()
    mu0 = (1 - y) @ z / (1 - y).sum()
    mean = z.mean(axis=0)
    centered = z - mean
    delta = mu1 - mu0
    covariance = centered.T @ centered / len(z)
    covariance -= prior * (1 - prior) * np.outer(delta, delta)
    covariance = (covariance + covariance.T) * 0.5
    mean_variance = float(np.trace(covariance) / z.shape[1])
    if not np.isfinite(mean_variance) or mean_variance <= 0:
        raise ValueError("Training must have positive within-class variance.")
    values, vectors = eigh(covariance, overwrite_a=True, check_finite=False,
                           driver="evd")
    tolerance = 1e-9 * max(1.0, float(values[-1]))
    if values[0] < -tolerance:
        raise ArithmeticError("Within-class covariance is not positive semidefinite.")
    values = np.maximum(values, 0)
    projected_delta = vectors.T @ delta
    models = {}
    for alpha in grid:
        regularized = (1 - alpha) * values + alpha * mean_variance
        coef = vectors @ (projected_delta / regularized)
        intercept = float(np.log(prior / (1 - prior)) - 0.5 * (mu1 + mu0) @ coef)
        models[float(alpha)] = SuccessPredictor(
            scaler.mean_.copy(), scaler.scale_.copy(), coef, intercept)
    diagnostics = {
        "questions": len(z), "dimensions": z.shape[1],
        "success_mass": float(y.sum()), "failure_mass": float((1 - y).sum()),
        "success_prior": prior, "within_class_mean_variance": mean_variance,
        "within_class_trace": float(values.sum()),
        "numerical_covariance_rank": int((values > tolerance).sum()),
        "largest_covariance_eigenvalues": values[-10:][::-1].tolist(),
    }
    return models, diagnostics
