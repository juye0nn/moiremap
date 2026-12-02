"""
Split-conformal calibration of per-pixel uncertainty.

Score: s = |y - mu| / sigma   (normalized residual, per output channel)
Interval: mu +- q * sigma, with q the ceil((n+1)(1-alpha))/n quantile of the
calibration scores.

Plain ("marginal") conformal only promises the target coverage *on average*
over the calibration distribution. Microscopy data quality varies a lot, so we
also implement Mondrian (group-conditional) conformal: images are binned by a
noise score computed from the image itself (no labels needed), and q is
calibrated separately within each bin.
"""
import numpy as np
from scipy.ndimage import gaussian_filter


def noise_score(img):
    """High-frequency residual energy: a label-free proxy for image quality."""
    return float(np.std(img - gaussian_filter(img, 1.5)))


def _q(scores, alpha):
    n = scores.shape[-1]
    lev = min(1.0, np.ceil((n + 1) * (1 - alpha)) / n)
    return np.quantile(scores, lev, axis=-1)


class Conformal:
    def __init__(self, alpha=0.1, n_bins=1):
        self.alpha, self.n_bins = alpha, n_bins

    def fit(self, Y, mu, sd, imgs, region):
        """Y, mu, sd: (n, C, h, w); imgs: (n, h, w)."""
        s = np.abs(Y - mu) / sd
        ns = np.array([noise_score(im) for im in imgs])
        self.edges = np.quantile(ns, np.linspace(0, 1, self.n_bins + 1)[1:-1])
        b = np.digitize(ns, self.edges)
        self.q = []
        for k in range(self.n_bins):
            sk = s[b == k][region]
            self.q.append(_q(np.moveaxis(sk, 1, 0).reshape(sk.shape[1], -1), self.alpha))
        self.q = np.array(self.q)                     # (bins, C)
        return self

    def multipliers(self, imgs):
        b = np.digitize([noise_score(im) for im in imgs], self.edges)
        return self.q[b]                              # (n, C)
