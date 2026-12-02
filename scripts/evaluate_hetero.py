"""
Heterobilayer benchmark on real material pairs + MOCVD case study.

    python scripts/evaluate_hetero.py

- Per pair and noise level: interior MAE of signed twist and process strain,
  GPA (mask tuned per noise level, process-window prior) vs hybrid model.
- Noise-binned conformal calibration of the hybrid's per-pixel uncertainty.
- Case study: WS2/WSe2 with the lattice constants measured in MOCVD-grown
  heterojunctions (arXiv:1801.08053) used as the process state of a vertical
  bilayer. Can a single noisy moire image recover that process strain?
"""
import os, sys, json
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from moiremap import hetero
from moiremap.hetero import H_MEAN, H_STD, H_NAMES, pair_info, hybrid_channels, maps
from moiremap.materials import PAIRS, LATTICE, MOCVD_WS2_WSE2
from moiremap.gpa import gpa_hetero
from moiremap.unet import MoireUNet
from moiremap.conformal import Conformal
from moiremap.simulate import field_from_J0, render, degrade

torch.set_num_threads(2)
NOISES = [0.25, 0.75, 1.0]
N_PER = 30
ALPHA = 0.1
B = 16
inner = (slice(None), slice(None), slice(B, -B), slice(B, -B))
INFOS = [pair_info(p) for p in PAIRS]

model = MoireUNet(in_ch=6, residual=True)
model.load_state_dict(torch.load("results/hetero_res.pt"))
model.eval()


def predict(X, P):
    Z = hybrid_channels(X, P, INFOS)
    mus, sds = [], []
    with torch.no_grad():
        for i in range(0, len(Z), 20):
            mu, lv = model(torch.tensor(Z[i:i+20]))
            mus.append(mu.numpy()); sds.append((0.5 * lv).exp().numpy())
    return (np.concatenate(mus) * H_STD[None, :, None, None] + H_MEAN[None, :, None, None],
            np.concatenate(sds) * H_STD[None, :, None, None])


def gpa_batch(X, P, sigma):
    return np.stack([gpa_hetero(x[0], INFOS[p], sigma) for x, p in zip(X, P)])


def mae(A, Y):
    return np.abs(A - Y)[inner].mean((0, 2, 3))


def dataset_for(k, n, seed, noise):
    rng = np.random.default_rng(seed)
    X = np.zeros((n, 1, 128, 128), np.float32); Y = np.zeros((n, 4, 128, 128), np.float32)
    for i in range(n):
        X[i, 0], Y[i] = hetero.make_example(rng, INFOS[k], noise)
    return X, Y, np.full(n, k)


if __name__ == "__main__":
    os.makedirs("figures", exist_ok=True)
    # ---- calibration ----
    Xc, Yc, Pc, _ = hetero.make_dataset(600, seed=13)
    mu_c, sd_c = predict(Xc, Pc)
    conf = Conformal(ALPHA, 5).fit(Yc, mu_c, sd_c, Xc[:, 0], inner)

    res = {"pairs": [i["name"] for i in INFOS], "noise_levels": NOISES, "n_per_pair": N_PER,
           "mismatch_pct": {i["name"]: round(100 * (i["a2_nm"] / i["a1_nm"] - 1), 2) for i in INFOS},
           "twist_window_deg": {i["name"]: [i["min_twist"], round(i["twist_max"], 2)] for i in INFOS},
           "rows": []}
    for nz in NOISES:
        # tune GPA mask on a small mixed validation set at this noise
        Xv, Yv, Pv, _ = hetero.make_dataset(40, seed=int(700 + 100 * nz), noise=nz)
        sig = min([1.5, 2.0, 2.5, 3.0], key=lambda s: mae(gpa_batch(Xv, Pv, s), Yv)[0])
        for k, inf in enumerate(INFOS):
            X, Y, P = dataset_for(k, N_PER, int(1000 * nz) + 17 * k + 5, nz)
            G = gpa_batch(X, P, sig)
            mu, sd = predict(X, P)
            qm = conf.multipliers(X[:, 0])[:, :, None, None]
            cov = (np.abs(Y - mu) <= qm * sd)[inner].mean((0, 2, 3))
            row = {"pair": inf["name"], "noise": nz, "gpa_sigma": sig,
                   "gpa_mae": mae(G, Y).round(5).tolist(), "hybrid_mae": mae(mu, Y).round(5).tolist(),
                   "coverage": cov.round(4).tolist(),
                   "interval_halfwidth": (qm * sd)[inner].mean((0, 2, 3)).round(5).tolist()}
            res["rows"].append(row)
            print(f"noise {nz:.2f} {inf['name']:13s} twist MAE GPA {row['gpa_mae'][0]:.4f} hybrid "
                  f"{row['hybrid_mae'][0]:.4f} deg | process strain MAE (mean of 3) GPA "
                  f"{np.mean(row['gpa_mae'][1:]):.4f} hybrid {np.mean(row['hybrid_mae'][1:]):.4f} % | "
                  f"coverage {cov.mean():.3f}", flush=True)

    # ---- MOCVD case study ----
    m = MOCVD_WS2_WSE2
    inf = [i for i in INFOS if i["name"] == "WS2/WSe2"][0]
    k_ws = INFOS.index(inf)
    d_nom = inf["d_nom"]
    d_meas = 1 - m["WS2"] / m["WSe2"]
    e_true = d_meas - d_nom                                   # isotropic process strain
    rng = np.random.default_rng(42)
    imgs, preds = {}, {}
    for label, d_eff in [("relaxed", d_nom), ("MOCVD", d_meas)]:
        J0 = d_eff * np.eye(2)
        u, J = field_from_J0(rng, J0, disorder_max_deg=0.05, registry_nm=inf["a1_nm"])
        imgs[label] = (degrade(render(u, inf["a1_nm"]), 0.75, rng), maps(J, d_nom))
    x = imgs["MOCVD"][0][None, None]
    mu, sd = predict(x, np.array([k_ws]))
    q = conf.multipliers(x[:, 0])[0][:, None, None]
    g = gpa_hetero(x[0, 0], inf, 2.0)
    iso = lambda M: (M[1] + M[2]) / 2
    c = np.s_[B:-B, B:-B]
    est = float(iso(mu[0])[c].mean()); hw = float(iso(q * sd[0])[c].mean())
    case = {"pair": "WS2/WSe2", "source": m["src"],
            "relaxed_mismatch_moire_equiv_pct": round(100 * d_nom, 3),
            "mocvd_mismatch_moire_equiv_pct": round(100 * d_meas, 3),
            "true_isotropic_process_strain_pct": round(100 * e_true, 3),
            "hybrid_estimate_pct": round(est, 3), "hybrid_90pct_halfwidth_pct": round(hw, 3),
            "gpa_estimate_pct": round(float(iso(g)[c].mean()), 3),
            "noise_level": 0.75}
    res["mocvd_case"] = case
    print(json.dumps(case, indent=1))
    json.dump(res, open("results/hetero_benchmark.json", "w"), indent=1)

    # ---- figures ----
    names = [i["name"] for i in INFOS]
    r1 = [r for r in res["rows"] if r["noise"] == 1.0]
    fig, ax = plt.subplots(1, 3, figsize=(16, 4))
    y = np.arange(len(names))
    for a, (title, f) in zip(ax[:2], [("Signed twist error (deg)", lambda v: v[0]),
                                       ("Process strain error (%, mean of 3)", lambda v: np.mean(v[1:]))]):
        a.barh(y - 0.2, [f(r["gpa_mae"]) for r in r1], 0.4, label="GPA (tuned + process prior)", color="#2D5DA1")
        a.barh(y + 0.2, [f(r["hybrid_mae"]) for r in r1], 0.4, label="Hybrid", color="#059669")
        a.set_yticks(y); a.set_yticklabels(names); a.set_title(title + ", noise 1.0"); a.invert_yaxis()
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, fontsize=9, frameon=False)
    for nz, mk in zip(NOISES, ["o", "s", "D"]):
        rr = [r for r in res["rows"] if r["noise"] == nz]
        ax[2].plot([np.mean(r["coverage"]) for r in rr], y, mk, label=f"noise {nz}")
    ax[2].axvline(0.9, color="k", ls="--", lw=1); ax[2].set_xlim(0.75, 1.0)
    ax[2].set_yticks(y); ax[2].set_yticklabels(names); ax[2].invert_yaxis()
    ax[2].set_title("Coverage of 90% intervals"); ax[2].legend(fontsize=8, loc="lower left")
    plt.tight_layout(rect=(0, 0, 1, 0.92)); plt.savefig("figures/hetero_benchmark.png", dpi=150); plt.close()

    fig, ax = plt.subplots(1, 4, figsize=(17, 4))
    for a, lab in zip(ax[:2], ["relaxed", "MOCVD"]):
        a.imshow(imgs[lab][0], cmap="afmhot"); a.set_xticks([]); a.set_yticks([])
    ax[0].set_title(f"WS2/WSe2, relaxed lattice constants\n(mismatch {100*(LATTICE['WSe2']['a']/LATTICE['WS2']['a']-1):.2f}%)")
    ax[1].set_title(f"WS2/WSe2, MOCVD-measured lattice constants\n(mismatch {100*(m['WSe2']/m['WS2']-1):.2f}%), noise 0.75")
    h = ax[2].imshow(iso(mu[0]), cmap="RdBu_r", vmin=100 * e_true - 0.3, vmax=100 * e_true + 0.3)
    plt.colorbar(h, ax=ax[2], fraction=0.046); ax[2].set_xticks([]); ax[2].set_yticks([])
    ax[2].set_title("Recovered isotropic process strain (%)")
    vals = [100 * e_true, case["gpa_estimate_pct"], est]
    ax[3].bar([0, 1, 2], vals, color=["0.5", "#2D5DA1", "#059669"])
    ax[3].errorbar([2], [est], yerr=[hw], color="k", capsize=6)
    ax[3].set_xticks([0, 1, 2]); ax[3].set_xticklabels(["from measured\nlattice constants", "GPA", "Hybrid\n(90% interval)"])
    ax[3].set_ylabel("isotropic process strain (%)"); ax[3].axhline(0, color="k", lw=0.8)
    ax[3].set_title("Process strain from one moiré image")
    plt.tight_layout(); plt.savefig("figures/mocvd_case.png", dpi=150); plt.close()
    print("saved figures/hetero_benchmark.png, figures/mocvd_case.png, results/hetero_benchmark.json")
