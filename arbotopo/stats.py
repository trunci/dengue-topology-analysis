"""Shared statistics helpers: exact weighted logistic fit, fast weighted AUC with bootstrap."""
import numpy as np
from sklearn.linear_model import LogisticRegression


def logit_fit(X, pos, neg, C=1e3):
    """Weighted logistic regression on grouped data (exact Newton solver)."""
    Xa = np.vstack([X, X]); ya = np.r_[np.ones(len(X)), np.zeros(len(X))]
    wa = np.r_[pos, neg].astype(float); k = wa > 0
    return LogisticRegression(solver="newton-cholesky", C=C, tol=1e-10, max_iter=500).fit(Xa[k], ya[k], sample_weight=wa[k])


class FastAUC:
    """Weighted AUC for a fixed score vector; cheap to recompute under new weights."""
    def __init__(self, score):
        _, self.g = np.unique(np.asarray(score, float), return_inverse=True)
        self.k = self.g.max() + 1

    def __call__(self, pos, neg):
        P = np.bincount(self.g, weights=pos, minlength=self.k); N = np.bincount(self.g, weights=neg, minlength=self.k)
        below = np.cumsum(N) - N
        return float((P * (below + 0.5 * N)).sum() / (P.sum() * N.sum()))


def boot_auc(scores: dict, pos, neg, B=500, seed=0):
    """Point AUCs and Poisson-bootstrap replicates for several scores on the same cells."""
    rng = np.random.default_rng(seed)
    fa = {k: FastAUC(s) for k, s in scores.items()}
    point = {k: f(pos, neg) for k, f in fa.items()}
    reps = {k: np.empty(B) for k in fa}
    for b in range(B):
        pb, nb = rng.poisson(pos).astype(float), rng.poisson(neg).astype(float)
        for k, f in fa.items():
            reps[k][b] = f(pb, nb)
    return point, reps
