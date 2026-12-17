"""Views = geometry transformations of embeddings: standardize -> PCA(d) -> [whiten] -> [rotate].

All views are fit on the CONTEXT X only (unsupervised; no labels, no test rows). The same fitted
view is used for scoring (prequential / K-fold on the context) and for the final test prediction.

Rotations
  rot = -1            identity (plain PCA basis; label signal may be concentrated in few columns)
  rot >= 0, mix = 1   Haar-random rotation (RoFE): equalizes column variances, spreads signal densely
  rot >= 0, mix < 1   partial rotation expm(mix * S), S a random skew-symmetric generator scaled so that
                      mix = 1 would rotate by angles spread over (-pi, pi]; interpolates between the two
Note: TFMs standardize columns internally, so an unrotated, unwhitened PCA view reaches the model
effectively whitened. Rotating UNwhitened scores preserves Euclidean PCA geometry (RoFE's point);
whitened views give every direction equal weight (Mahalanobis geometry).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ViewSpec:
    d: int
    whiten: bool
    rot: int            # -1 = identity; otherwise rotation index (seeded)
    mix: float = 1.0    # rotation strength (1 = Haar); ignored for rot = -1

    @property
    def name(self) -> str:
        base = f"d{self.d}_w{int(self.whiten)}_r{self.rot}"
        return base + (f"_m{self.mix:g}" if self.rot >= 0 and self.mix < 1 else "")


def make_view_specs(dims, whiten_opts, n_rotations, mixes=(1.0,), whiten_rotations=True) -> list[ViewSpec]:
    specs = []
    for d in dims:
        for w in whiten_opts:
            specs.append(ViewSpec(int(d), bool(w), -1))
            if w and not whiten_rotations:
                continue
            for r in range(n_rotations):
                for m in mixes:
                    specs.append(ViewSpec(int(d), bool(w), int(r), float(m)))
    return specs


def haar_rotation(d: int, seed) -> np.ndarray:
    """Haar-distributed random orthogonal matrix (QR of a Gaussian, sign-corrected)."""
    rng = np.random.default_rng(seed)
    a = rng.standard_normal((d, d))
    q, r = np.linalg.qr(a)
    return q * np.sign(np.diag(r))


def partial_rotation(d: int, seed, mix: float) -> np.ndarray:
    """expm(mix * S) for a random skew-symmetric S with eigen-angles spread over ~(-pi, pi]."""
    rng = np.random.default_rng(seed)
    g = rng.standard_normal((d, d))
    s = (g - g.T) / 2 * (np.pi / np.sqrt(d))
    lam, v = np.linalg.eigh(1j * s)                     # i*S is Hermitian
    r = (v * np.exp(-1j * mix * lam)) @ v.conj().T      # expm(mix*S) = V exp(-i mix Λ) V^H
    return r.real


class FittedView:
    def __init__(self, spec, mu, sd, comps, scale, rot):
        self.spec, self.mu, self.sd, self.comps, self.scale, self.rot = spec, mu, sd, comps, scale, rot
        self.d_eff = comps.shape[0]

    def transform(self, x: np.ndarray) -> np.ndarray:
        z = (x - self.mu) / self.sd
        p = z @ self.comps.T
        if self.scale is not None:
            p = p / self.scale
        if self.rot is not None:
            p = p @ self.rot
        return p.astype(np.float32)


class ViewFitter:
    """Caches the SVD of the standardized context so many views share one decomposition."""

    def __init__(self, x_ctx: np.ndarray, rot_seed: int = 0):
        x_ctx = np.asarray(x_ctx, np.float64)
        self.mu = x_ctx.mean(0)
        self.sd = x_ctx.std(0) + 1e-8
        z = (x_ctx - self.mu) / self.sd
        _, s, vt = np.linalg.svd(z, full_matrices=False)
        self.s, self.vt, self.n = s, vt, x_ctx.shape[0]
        self.rot_seed = rot_seed

    def d_eff(self, spec: ViewSpec) -> int:
        return int(min(spec.d, self.n - 1, self.vt.shape[0]))

    def key(self, spec: ViewSpec):
        """Specs with the same key produce identical views (used to drop duplicates when d is capped)."""
        return (self.d_eff(spec), spec.whiten, spec.rot, spec.mix if spec.rot >= 0 else 1.0)

    def fit(self, spec: ViewSpec) -> FittedView:
        d_eff = self.d_eff(spec)
        comps = self.vt[:d_eff]
        scale = None
        if spec.whiten:
            scale = self.s[:d_eff] / np.sqrt(max(self.n - 1, 1)) + 1e-8
        rot = None
        if spec.rot >= 0:
            seed = [self.rot_seed, spec.rot, d_eff]
            rot = haar_rotation(d_eff, seed) if spec.mix >= 1 else partial_rotation(d_eff, seed, spec.mix)
        return FittedView(spec, self.mu, self.sd, comps, scale, rot)


def column_variance_spread(fv: FittedView, x: np.ndarray) -> float:
    """Coefficient of variation of column variances after the view (0 = perfectly equalized)."""
    v = fv.transform(x).var(0)
    return float(v.std() / (v.mean() + 1e-12))
