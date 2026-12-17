"""Synthetic anisotropic 'embeddings' for exercising the pipeline without downloads or a GPU."""
import os
import numpy as np

os.makedirs("data/emb_stub", exist_ok=True)
rng = np.random.default_rng(0)
D, C = 256, 10
spec = np.arange(1, D + 1) ** -0.7                       # power-law (anisotropic) spectrum
basis = np.linalg.qr(rng.standard_normal((D, D)))[0]
means = rng.standard_normal((C, D)) * 0.25               # class signal spread over many directions
nuis = np.zeros(D); nuis[:5] = 3.0                       # strong nuisance in top directions
def sample(n):
    y = rng.integers(0, C, n)
    z = rng.standard_normal((n, D)) * np.sqrt(spec) * 3 + means[y] + rng.standard_normal((n, 1)) * nuis
    return (z @ basis.T + 1.0).astype(np.float32), y
Xtr, ytr = sample(4000); Xte, yte = sample(2000)
np.savez_compressed("data/emb_stub/synth__fake.npz", X_train=Xtr, y_train=ytr, X_test=Xte, y_test=yte,
                    class_names=np.array([str(c) for c in range(C)]))
print("wrote data/emb_stub/synth__fake.npz")
