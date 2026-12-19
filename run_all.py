"""Temperature-profile and surface-temperature retrieval from simulated IASI-like spectra:
optimal estimation vs neural networks, under nominal noise, degraded noise and unseen clouds.
Writes results/results.json, results/rmse_profiles.png, results/spectra.png."""
import json, os, time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from satret.physics import sample_states, NU, P
from satret.retrieval import pack, forward, OptimalEstimation, NNRetrieval, NL

NOISE = 0.3; N_TRAIN = 60000; N_TEST = 300
TROPO = P > 200; STRATO = P <= 200


def cloudy(n, rng):
    return {"cloud_frac": rng.uniform(0.2, 0.8, n), "cloud_p": rng.uniform(400, 850, n)}


def scores(x_hat, sd, x):
    err = x_hat - x
    cov = np.abs(err) <= 1.645 * sd
    return {"T_rmse_troposphere_K": round(float(np.sqrt((err[:, :NL][:, TROPO] ** 2).mean())), 2),
            "T_rmse_stratosphere_K": round(float(np.sqrt((err[:, :NL][:, STRATO] ** 2).mean())), 2),
            "Ts_rmse_K": round(float(np.sqrt((err[:, NL] ** 2).mean())), 2),
            "coverage90_T": round(float(cov[:, :NL].mean()), 3), "coverage90_Ts": round(float(cov[:, NL].mean()), 3)}, \
        np.sqrt((err[:, :NL] ** 2).mean(0))


def main():
    os.makedirs("results", exist_ok=True); t0 = time.time(); rng = np.random.default_rng(0)
    Xtr = pack(*sample_states(N_TRAIN, rng)); Ytr = forward(Xtr) + rng.normal(0, NOISE, (N_TRAIN, len(NU)))
    half = N_TRAIN // 2; cl = cloudy(half, rng)
    Ytr_cloud = Ytr.copy(); Ytr_cloud[:half] = forward(Xtr[:half], **cl) + rng.normal(0, NOISE, (half, len(NU)))
    print("simulated", round(time.time() - t0), "s")
    nn_clear = NNRetrieval(seed=0).fit(Ytr, Xtr, epochs=60)
    nn_cloud = NNRetrieval(seed=0).fit(Ytr_cloud, Xtr, epochs=60)
    oe = OptimalEstimation(Xtr, NOISE)
    print("trained", round(time.time() - t0), "s")
    Xte = pack(*sample_states(N_TEST, rng)); clean = forward(Xte)
    tests = {"nominal noise (0.3 K)": clean + rng.normal(0, 0.3, clean.shape),
             "degraded noise (1.0 K)": clean + rng.normal(0, 1.0, clean.shape),
             "unseen clouds (20-80% cover)": forward(Xte, **cloudy(N_TEST, rng)) + rng.normal(0, 0.3, clean.shape)}
    prior_rmse = float(np.sqrt(((Xtr.mean(0)[:NL] - Xte[:, :NL]) ** 2).mean()))
    res = {"n_train": N_TRAIN, "n_test": N_TEST, "channels": len(NU), "levels": NL,
           "prior_only_T_rmse_K": round(prior_rmse, 2), "tests": {}, "timing_ms_per_spectrum": {}}
    prof = {}
    for name, Y in tests.items():
        res["tests"][name] = {}
        t = time.time(); R = [oe.retrieve(y) for y in Y]; t_oe = (time.time() - t) / len(Y) * 1000
        xo = np.array([r[0] for r in R]); so = np.array([r[1] for r in R])
        res["tests"][name]["optimal estimation"], prof[(name, "OE")] = scores(xo, so, Xte)
        t = time.time(); mu, sd = nn_clear.predict(Y); t_nn = (time.time() - t) / len(Y) * 1000
        res["tests"][name]["neural net (clear-sky training)"], prof[(name, "NN")] = scores(mu, sd, Xte)
        mu, sd = nn_cloud.predict(Y)
        res["tests"][name]["neural net (trained with clouds)"], prof[(name, "NNc")] = scores(mu, sd, Xte)
        res["timing_ms_per_spectrum"] = {"optimal estimation": round(t_oe, 2), "neural net": round(t_nn, 4)}
        print(name, json.dumps(res["tests"][name]))
    res["runtime_s"] = round(time.time() - t0)
    json.dump(res, open("results/results.json", "w"), indent=2)
    fig, axs = plt.subplots(1, 3, figsize=(12, 4.2), sharey=True)
    for ax, name in zip(axs, tests):
        for key, c, lab in [("OE", "#7f8c8d", "optimal estimation"), ("NN", "#c0392b", "NN, clear-sky training"), ("NNc", "#117a65", "NN, trained with clouds")]:
            ax.plot(prof[(name, key)], P, c=c, label=lab)
        ax.set_yscale("log"); ax.set_ylim(1000, 5); ax.set_xlabel("temperature RMSE (K)"); ax.set_title(name, fontsize=9)
    axs[0].set_ylabel("pressure (hPa)"); axs[0].legend(fontsize=7); fig.tight_layout(); fig.savefig("results/rmse_profiles.png", dpi=150)
    fig, ax = plt.subplots(figsize=(8, 3))
    for i in range(3):
        ax.plot(NU, tests["nominal noise (0.3 K)"][i], lw=0.7)
    ax.set_xlabel("wavenumber (cm$^{-1}$)"); ax.set_ylabel("brightness temperature (K)"); ax.set_title("simulated spectra", fontsize=9)
    fig.tight_layout(); fig.savefig("results/spectra.png", dpi=150)


if __name__ == "__main__":
    main()
