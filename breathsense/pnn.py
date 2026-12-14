"""Probabilistic Neural Network (Specht, 1990): pattern layer of Gaussian
kernels, summation layer per class, output = argmax of class density.
Also used as a feature layer: leave-one-out log-posteriors feed the hybrids."""
import numpy as np
from scipy.special import logsumexp
from scipy.spatial.distance import cdist


class PNN:
    def __init__(self, sigma=1.0, chunk=512):
        self.sigma, self.chunk = sigma, chunk

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        self.patterns_ = [np.asarray(X[y == c], dtype=np.float64) for c in self.classes_]
        self.log_prior_ = np.log(np.array([len(p) for p in self.patterns_]) / len(X))
        return self

    def log_density(self, X, loo=False):
        """(n, n_classes) log p(x|c). loo=True: X is the training set itself,
        each sample is excluded from its own pattern layer (avoids leakage)."""
        X = np.asarray(X, dtype=np.float64)
        out = np.zeros((len(X), len(self.classes_)))
        for ci, P in enumerate(self.patterns_):
            for s in range(0, len(X), self.chunk):
                D = cdist(X[s : s + self.chunk], P, "sqeuclidean")
                K = -D / (2 * self.sigma ** 2)
                if loo:  # self-distance is exactly 0 -> mask the matching pattern
                    K[D == 0] = -np.inf
                    n = np.maximum((D != 0).sum(1), 1)
                else:
                    n = len(P)
                out[s : s + self.chunk, ci] = logsumexp(K, axis=1) - np.log(n)
        return out

    def log_posterior(self, X, loo=False):
        s = self.log_density(X, loo) + self.log_prior_
        s = np.where(np.isfinite(s), s, -1e6)
        return s - logsumexp(s, axis=1, keepdims=True)

    def predict_proba(self, X):
        return np.exp(self.log_posterior(X))

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(1)]

    def tune_sigma(self, X, y, factors=(0.2, 0.3, 0.5, 0.75, 1.0, 1.5)):
        """Pick sigma by leave-one-out accuracy on the training set."""
        base, best = np.sqrt(X.shape[1]), (-1, None)
        for f in factors:
            self.sigma = f * base
            self.fit(X, y)
            acc = (self.classes_[self.log_posterior(X, loo=True).argmax(1)] == y).mean()
            if acc > best[0]:
                best = (acc, self.sigma)
        self.sigma = best[1]
        return self.fit(X, y)
