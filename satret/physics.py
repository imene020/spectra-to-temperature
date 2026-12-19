"""A small clear-sky / cloudy infrared radiative-transfer model for an IASI-like sounder.

Atmosphere: 40 pressure levels from 1000 to 5 hPa. Absorbers: a well-mixed CO2-like gas whose
absorption peaks at 667 cm-1 (temperature sounding band), water vapour (lines 1300-1500 cm-1 plus a
continuum in the 800-1000 cm-1 window) and an ozone-like band at 1040 cm-1. Top-of-atmosphere radiance
= surface emission attenuated by the atmosphere + emission of each layer weighted by its transmittance,
converted to brightness temperature. Realistic enough to produce IASI-like weighting functions; not a
replacement for RTTOV or 4A/OP.
"""
import numpy as np

P = np.geomspace(1000.0, 5.0, 40)                       # hPa, surface -> top
Z = -7.0 * np.log(P / 1000.0)                          # approx. altitude, km
NU = np.linspace(650.0, 1500.0, 340)                  # cm-1
C1, C2 = 1.191042e-5, 1.4387770                        # mW/(m2 sr cm-4), K cm

# absorption cross-section shapes (arbitrary units, tuned for sensible weighting functions)
_k_co2 = 1.1e3 * np.exp(-np.abs(NU - 667.0) / 18.0) + 2.0 * np.exp(-np.abs(NU - 720.0) / 45.0)
_k_co2 += 0.8 * np.exp(-((NU - 960.0) / 25.0) ** 2) + 0.05
_k_h2o_line = 60.0 * (1 + np.sin(NU / 3.1) ** 8) * np.clip((NU - 1250.0) / 120.0, 0, None) ** 1.5
_k_h2o_cont = 0.25 * (800.0 / NU) ** 2
_k_o3 = 40.0 * np.exp(-((NU - 1040.0) / 12.0) ** 2)


def planck(nu, T):
    return C1 * nu ** 3 / (np.exp(C2 * nu / T) - 1.0)


def bt(nu, L):
    return C2 * nu / np.log(1.0 + C1 * nu ** 3 / np.maximum(L, 1e-12))


def standard_profile():
    """Mid-latitude-like temperature: lapse rate 6.5 K/km to an 11-km tropopause, then warming."""
    T = 288.0 - 6.5 * np.minimum(Z, 11.0)
    T = T + np.where(Z > 20, 1.0 * (Z - 20), 0)
    return T


def sample_states(n, rng):
    """Random temperature profiles (vertically correlated perturbations), surface temperature,
    humidity scale and ozone scale."""
    L = 2.5
    cov = 4.0 ** 2 * np.exp(-((Z[:, None] - Z[None, :]) / L) ** 2)
    chol = np.linalg.cholesky(cov + 1e-6 * np.eye(len(Z)))
    T = standard_profile()[None, :] + (chol @ rng.normal(size=(len(Z), n))).T
    T += rng.normal(0, 6, (n, 1)) * np.exp(-Z / 6)[None, :]        # air-mass (season / latitude) shift near the surface
    Ts = T[:, 0] + rng.normal(0, 3, n)
    q = np.exp(rng.normal(0, 0.45, n))                             # total water vapour scale
    o3 = np.exp(rng.normal(0, 0.2, n))
    return T, Ts, q, o3


def radiance(T, Ts, q, o3, cloud_frac=None, cloud_p=None):
    """Brightness-temperature spectrum (n, n_channels) for states (n, levels)."""
    n = T.shape[0]
    dp = -np.diff(P, append=P[-1] * 0.5)                           # layer pressure thickness (hPa), positive
    h2o_profile = np.exp(-Z / 2.2)                                 # water vapour decreases fast with height
    o3_profile = np.exp(-((Z - 24) / 6) ** 2)
    # optical depth of each layer and channel: (n, L, C)
    tau = (dp[None, :, None] / 1000.0) * (_k_co2[None, None, :] * 1.0
                                          + q[:, None, None] * h2o_profile[None, :, None] * (_k_h2o_line + _k_h2o_cont)[None, None, :] * 8.0
                                          + o3[:, None, None] * o3_profile[None, :, None] * _k_o3[None, None, :] * 0.4)
    # transmittance from each level to space
    cum_above = np.cumsum(tau[:, ::-1, :], axis=1)[:, ::-1, :]     # optical depth from layer l to top
    trans_top = np.exp(-cum_above)                                 # (n, L, C) from bottom of layer l
    trans_next = np.concatenate([trans_top[:, 1:, :], np.ones((n, 1, len(NU)))], axis=1)
    B = planck(NU[None, None, :], T[:, :, None])
    L_atm = (B * (trans_next - trans_top)).sum(1)
    L_sfc = 0.98 * planck(NU[None, :], Ts[:, None]) * trans_top[:, 0, :]
    L_clear = L_atm + L_sfc
    if cloud_frac is not None:
        # opaque cloud at pressure cloud_p covering cloud_frac of the field of view
        k = np.array([np.argmin(np.abs(P - cp)) for cp in cloud_p])
        Tc = T[np.arange(n), k]
        L_cld = planck(NU[None, :], Tc[:, None]) * trans_top[np.arange(n), k, :] + \
            np.stack([(B[i, k[i]:] * (trans_next[i, k[i]:] - trans_top[i, k[i]:])).sum(0) for i in range(n)])
        f = cloud_frac[:, None]
        L_clear = (1 - f) * L_clear + f * L_cld
    return bt(NU[None, :], L_clear)


