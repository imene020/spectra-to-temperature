"""Two retrieval approaches for x = [T(40 levels), Ts, ln q, ln o3] from brightness temperatures y.

* Optimal estimation (Rodgers 2000): Gauss–Newton with a climatological prior and finite-difference
  Jacobians of the forward model; gives a posterior covariance.
* Neural network: PCA-compressed spectra -> MLP predicting a Gaussian mean and variance per output
  (heteroscedastic regression), trained on simulations. Amortised: one forward pass per spectrum.
"""
import numpy as np
import torch
import torch.nn as nn
from .physics import radiance, P

NL = len(P)


def pack(T, Ts, q, o3):
    return np.column_stack([T, Ts, np.log(q), np.log(o3)])


def unpack(x):
    return x[:, :NL], x[:, NL], np.exp(x[:, NL + 1]), np.exp(x[:, NL + 2])


def forward(x, chunk=500, **kw):
    """Forward model in chunks (the layer x channel arrays are large)."""
    out = []
    for i in range(0, len(x), chunk):
        sub = {k: (v[i:i + chunk] if isinstance(v, np.ndarray) else v) for k, v in kw.items()}
        out.append(radiance(*unpack(x[i:i + chunk]), **sub))
    return np.concatenate(out)


class OptimalEstimation:
    def __init__(self, X_prior, noise_k):
        self.xa = X_prior.mean(0); self.Sa = np.cov(X_prior.T) + 1e-4 * np.eye(X_prior.shape[1])
        self.Sa_inv = np.linalg.inv(self.Sa); self.se = noise_k ** 2

    def jacobian(self, x, h=None):
        n = len(x); h = np.full(n, 0.2); h[NL + 1:] = 0.02
        X = np.repeat(x[None, :], n + 1, axis=0); X[1:] += np.diag(h)
        Y = forward(X)
        return Y[0], (Y[1:] - Y[0]).T / h[None, :]

    def retrieve(self, y, iters=4):
        x = self.xa.copy()
        for _ in range(iters):
            f, K = self.jacobian(x)
            A = K.T @ K / self.se + self.Sa_inv
            b = K.T @ (y - f + K @ (x - self.xa)) / self.se
            x = self.xa + np.linalg.solve(A, b)
        S = np.linalg.inv(A)
        return x, np.sqrt(np.diag(S))


class HeteroMLP(nn.Module):
    def __init__(self, d_in, d_out, h=256):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(d_in, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, 2 * d_out))
        self.d = d_out

    def forward(self, z):
        o = self.f(z); return o[:, :self.d], o[:, self.d:].clamp(-8, 6)


class NNRetrieval:
    def __init__(self, n_pc=60, seed=0):
        self.n_pc = n_pc; self.seed = seed

    def fit(self, Y, X, epochs=60, bs=512, lr=2e-3):
        torch.manual_seed(self.seed)
        self.ym = Y.mean(0); U, S, Vt = np.linalg.svd(Y - self.ym, full_matrices=False); self.V = Vt[:self.n_pc].T
        Z = (Y - self.ym) @ self.V; self.zs = Z.std(0) + 1e-6
        self.xm, self.xs = X.mean(0), X.std(0) + 1e-6
        Zt = torch.tensor(Z / self.zs, dtype=torch.float32); Xt = torch.tensor((X - self.xm) / self.xs, dtype=torch.float32)
        self.m = HeteroMLP(self.n_pc, X.shape[1]); opt = torch.optim.Adam(self.m.parameters(), lr=lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
        n = len(Zt)
        for _ in range(epochs):
            perm = torch.randperm(n)
            for i in range(0, n, bs):
                idx = perm[i:i + bs]; mu, lv = self.m(Zt[idx])
                loss = (0.5 * (lv + (Xt[idx] - mu) ** 2 / lv.exp())).mean()
                opt.zero_grad(); loss.backward(); opt.step()
            sched.step()
        self.m.eval(); return self

    @torch.no_grad()
    def predict(self, Y):
        Z = torch.tensor(((Y - self.ym) @ self.V) / self.zs, dtype=torch.float32)
        mu, lv = self.m(Z)
        return mu.numpy() * self.xs + self.xm, np.exp(0.5 * lv.numpy()) * self.xs
