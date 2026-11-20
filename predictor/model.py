"""Small success predictor for cached, final-layer question vectors.

The answering model stays fixed. No answer text enters this predictor.
Model arrays stay on the remote volume with the training data.
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.special import expit


@dataclass
class SuccessPredictor:
    mean: np.ndarray
    scale: np.ndarray
    coef: np.ndarray
    intercept: float

    def predict(self, features, bounds=(0.005, 0.995)):
        x = np.array(features, dtype=np.float32, copy=True)
        if x.ndim != 2 or x.shape[1] != len(self.coef):
            raise ValueError("Input must have one row per question and the expected feature count.")
        if not np.isfinite(x).all():
            raise ValueError("Features must be finite.")
        # Preserve sklearn StandardScaler's float32 intermediate rounding.
        x -= self.mean
        x /= self.scale
        p = expit(x @ self.coef + self.intercept)
        return np.clip(p, *bounds) if bounds is not None else p

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, mean=self.mean, scale=self.scale,
                 coef=self.coef, intercept=np.array(self.intercept))

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as z:
            model = cls(z["mean"].copy(), z["scale"].copy(),
                        z["coef"].copy(), float(z["intercept"]))
        if (model.coef.ndim != 1 or model.mean.shape != model.coef.shape
                or model.scale.shape != model.coef.shape
                or not np.isfinite(np.r_[model.mean, model.scale, model.coef,
                                         model.intercept]).all()
                or (model.scale <= 0).any()):
            raise ValueError("Invalid model arrays.")
        return model

    @classmethod
    def from_sklearn(cls, scaler, head):
        if not np.array_equal(head.classes_, [0, 1]):
            raise ValueError("The head must predict binary outcomes with class 1 meaning success.")
        return cls(scaler.mean_.copy(), scaler.scale_.copy(),
                   head.coef_[0].copy(), float(head.intercept_[0]))


def fit_head(features, successes, attempts, *, C=0.001, max_iter=3000, tol=1e-5):
    """Fit the original equal-question Bernoulli objective, without resampling labels."""
    import warnings
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    x = np.asarray(features, dtype=np.float32)
    c, n = np.asarray(successes, dtype=float), np.asarray(attempts, dtype=float)
    if (x.ndim != 2 or len(x) == 0 or c.shape != (len(x),) or n.shape != c.shape
            or not np.isfinite(x).all() or not np.isfinite(c).all()
            or not np.isfinite(n).all() or (n <= 0).any()
            or (c < 0).any() or (c > n).any()
            or (c != np.floor(c)).any() or (n != np.floor(n)).any()
            or not np.isfinite(C) or C <= 0):
        raise ValueError("Invalid features, outcome counts, or C.")
    y = c / n
    if y.sum() == 0 or (1 - y).sum() == 0:
        raise ValueError("Training must include successful and failed answers.")
    scaler = StandardScaler().fit(x)
    z = scaler.transform(x)
    # Two weighted rows represent each question's observed success fraction.
    # Their weights sum to one, regardless of the number of sampled answers.
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        head = LogisticRegression(C=C, max_iter=max_iter, tol=tol).fit(
            np.concatenate([z, z]), np.r_[np.ones(len(y)), np.zeros(len(y))],
            sample_weight=np.r_[y, 1 - y])
    return SuccessPredictor.from_sklearn(scaler, head)


def score(successes, attempts, predictions, groups=None):
    """Score binary outcomes, with equal question and equal group summaries."""
    c, n, p = (np.asarray(v, dtype=float) for v in (successes, attempts, predictions))
    if (c.ndim != 1 or not len(c) or c.shape != n.shape or p.shape != n.shape
            or not np.isfinite(np.r_[c, n, p]).all()
            or (n <= 0).any() or (c < 0).any() or (c > n).any()
            or (p <= 0).any() or (p >= 1).any()):
        raise ValueError("Invalid outcome counts or scoring probabilities.")
    y = c / n
    loss = -y * np.log(p) - (1 - y) * np.log1p(-p)
    result = {"questions": len(y), "answers": int(n.sum()),
              "nll": float(loss.mean()),
              "brier": float(np.mean(p * p - 2 * p * y + y)),
              "predicted": float(p.mean()), "observed": float(y.mean()),
              "frequency_mae": float(np.mean(np.abs(p - y)))}
    if groups is not None:
        groups = np.asarray(groups)
        if groups.shape != c.shape:
            raise ValueError("Each question must have one group.")
        per = {str(g): score(c[groups == g], n[groups == g], p[groups == g])
               for g in sorted(set(groups))}
        result["groups"] = per
        result["equal_group_nll"] = float(np.mean([v["nll"] for v in per.values()]))
    return result


def blend_predictions(final, middle, weight, bounds=(0.005, 0.995)):
    """Mix two probabilities. Weight zero keeps the final-layer baseline."""
    a, b = np.asarray(final, dtype=float), np.asarray(middle, dtype=float)
    if (a.shape != b.shape or a.ndim != 1 or not np.isfinite(weight)
            or not 0 <= weight <= 1 or not np.isfinite(np.r_[a, b]).all()
            or (a < 0).any() or (a > 1).any() or (b < 0).any() or (b > 1).any()):
        raise ValueError("Use matching probability arrays and a weight between zero and one.")
    p = (1 - weight) * a + weight * b
    return np.clip(p, *bounds) if bounds is not None else p
