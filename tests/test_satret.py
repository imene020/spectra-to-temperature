import numpy as np
from satret.physics import sample_states, radiance, NU, P, planck, bt
from satret.retrieval import pack, unpack, forward, OptimalEstimation


def test_planck_brightness_roundtrip():
    for T in [200.0, 250.0, 300.0]:
        assert abs(bt(900.0, planck(900.0, T)) - T) < 1e-6


def test_window_channel_sees_surface_and_co2_centre_sees_upper_air():
    rng = np.random.default_rng(0); T, Ts, q, o3 = sample_states(50, rng)
    y = radiance(T, Ts, q, o3)
    win = y[:, np.argmin(np.abs(NU - 900))]; co2 = y[:, np.argmin(np.abs(NU - 667))]
    assert np.corrcoef(win, Ts)[0, 1] > 0.8
    assert co2.mean() < win.mean() - 30


def test_clouds_cool_the_window():
    rng = np.random.default_rng(1); T, Ts, q, o3 = sample_states(20, rng)
    clear = radiance(T, Ts, q, o3)
    cld = radiance(T, Ts, q, o3, cloud_frac=np.full(20, 0.7), cloud_p=np.full(20, 500.0))
    k = np.argmin(np.abs(NU - 900))
    assert (cld[:, k] < clear[:, k] - 5).all()


def test_pack_roundtrip_and_chunked_forward():
    rng = np.random.default_rng(2); s = sample_states(7, rng); x = pack(*s)
    T, Ts, q, o3 = unpack(x)
    assert np.allclose(T, s[0]) and np.allclose(q, s[2])
    assert np.allclose(forward(x, chunk=3), radiance(*s))


def test_optimal_estimation_beats_prior():
    rng = np.random.default_rng(3)
    X = pack(*sample_states(3000, rng)); oe = OptimalEstimation(X, 0.3)
    xt = pack(*sample_states(5, rng)); y = forward(xt) + rng.normal(0, 0.3, (5, len(NU)))
    xr = np.array([oe.retrieve(v)[0] for v in y])
    assert np.sqrt(((xr[:, :40] - xt[:, :40]) ** 2).mean()) < 0.7 * np.sqrt(((X.mean(0)[:40] - xt[:, :40]) ** 2).mean())
