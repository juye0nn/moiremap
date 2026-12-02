"""
Zero-shot test: the heterobilayer model was trained on six pairs built from
literature lattice constants (a1 = 2.46-3.17 A). Here it is run, without any
retraining, on semiconductor pairs picked from the JARVIS-DFT 2D screening,
with lattice constants of 3.56-3.86 A that it has never seen.

    python scripts/zero_shot.py
"""
import os, sys, json
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from moiremap import hetero
from moiremap.hetero import H_MEAN, H_STD, hybrid_channels, info_from_constants, pair_info
from moiremap.materials import PAIRS
from moiremap.gpa import gpa_hetero
from moiremap.unet import MoireUNet
from moiremap.conformal import Conformal

torch.set_num_threads(2)
TEST = ["ZrS2/PtSe2", "HfS2/SnS2", "ZrSe2/SnSe2", "MoTe2/HfS2", "PtS2/HfS2", "GaS/GaSe"]
NOISES = [0.75, 1.0]
N_PER = 30
B = 16
inner = (slice(None), slice(None), slice(B, -B), slice(B, -B))

model = MoireUNet(in_ch=6, residual=True)
model.load_state_dict(torch.load("results/hetero_res.pt"))
model.eval()


def predict(X, P, infos):
    Z = hybrid_channels(X, P, infos)
    mus, sds = [], []
    with torch.no_grad():
        for i in range(0, len(Z), 20):
            mu, lv = model(torch.tensor(Z[i:i+20]))
            mus.append(mu.numpy()); sds.append((0.5 * lv).exp().numpy())
    return (np.concatenate(mus) * H_STD[None, :, None, None] + H_MEAN[None, :, None, None],
            np.concatenate(sds) * H_STD[None, :, None, None])


def mae(A, Y):
    return np.abs(A - Y)[inner].mean((0, 2, 3))


if __name__ == "__main__":
    scr = pd.read_csv("results/jarvis_pair_screening.csv").set_index("pair")
    infos = [info_from_constants(n, scr.loc[n, "a1_A"], scr.loc[n, "a2_A"]) for n in TEST]
    # calibration exactly as in the in-distribution benchmark (training pairs only)
    train_infos = [pair_info(p) for p in PAIRS]
    Xc, Yc, Pc, _ = hetero.make_dataset(600, seed=13)
    mu_c, sd_c = predict(Xc, Pc, train_infos)
    conf = Conformal(0.1, 5).fit(Yc, mu_c, sd_c, Xc[:, 0], inner)

    # pair-specific recalibration from simulation alone (no real labels needed)
    conf_pair = []
    for k, inf in enumerate(infos):
        rng = np.random.default_rng(500 + k)
        Xk = np.zeros((120, 1, 128, 128), np.float32); Yk = np.zeros((120, 4, 128, 128), np.float32)
        for i in range(120):
            Xk[i, 0], Yk[i] = hetero.make_example(rng, inf)
        m_k, s_k = predict(Xk, np.full(120, k), infos)
        conf_pair.append(Conformal(0.1, 3).fit(Yk, m_k, s_k, Xk[:, 0], inner))

    rows = []
    for nz in NOISES:
        for k, inf in enumerate(infos):
            rng = np.random.default_rng(int(1000 * nz) + 31 * k + 3)
            X = np.zeros((N_PER, 1, 128, 128), np.float32); Y = np.zeros((N_PER, 4, 128, 128), np.float32)
            for i in range(N_PER):
                X[i, 0], Y[i] = hetero.make_example(rng, inf, nz)
            P = np.full(N_PER, k)
            G = np.stack([gpa_hetero(x[0], inf, 2.0) for x in X])
            mu, sd = predict(X, P, infos)
            qm = conf.multipliers(X[:, 0])[:, :, None, None]
            cov = float((np.abs(Y - mu) <= qm * sd)[inner].mean())
            qr = conf_pair[k].multipliers(X[:, 0])[:, :, None, None]
            cov_r = float((np.abs(Y - mu) <= qr * sd)[inner].mean())
            row = {"pair": inf["name"], "noise": nz, "a1_A": round(10 * inf["a1_nm"], 4),
                   "mismatch_pct": round(100 * (inf["a2_nm"] / inf["a1_nm"] - 1), 2),
                   "gpa_mae": mae(G, Y).round(5).tolist(), "hybrid_mae": mae(mu, Y).round(5).tolist(),
                   "coverage": round(cov, 4), "coverage_recalibrated": round(cov_r, 4)}
            rows.append(row)
            print(f"noise {nz} {inf['name']:12s} a1 {row['a1_A']:.3f} A  mismatch {row['mismatch_pct']:.2f}% | "
                  f"twist MAE GPA {row['gpa_mae'][0]:.4f} hybrid {row['hybrid_mae'][0]:.4f} | process strain "
                  f"GPA {np.mean(row['gpa_mae'][1:]):.4f} hybrid {np.mean(row['hybrid_mae'][1:]):.4f} | "
                  f"coverage {cov:.3f} -> recalibrated {cov_r:.3f}", flush=True)

    ind = json.load(open("results/hetero_benchmark.json"))
    ref = [r for r in ind["rows"] if r["noise"] == 1.0]
    summary = {"test_pairs": TEST,
               "in_distribution_noise1": {
                   "hybrid_strain_mae_mean": round(float(np.mean([np.mean(r["hybrid_mae"][1:]) for r in ref])), 4),
                   "gpa_strain_mae_mean": round(float(np.mean([np.mean(r["gpa_mae"][1:]) for r in ref])), 4)},
               "zero_shot_noise1": {
                   "hybrid_strain_mae_mean": round(float(np.mean([np.mean(r["hybrid_mae"][1:]) for r in rows if r["noise"] == 1.0])), 4),
                   "gpa_strain_mae_mean": round(float(np.mean([np.mean(r["gpa_mae"][1:]) for r in rows if r["noise"] == 1.0])), 4),
                   "coverage_range": [min(r["coverage"] for r in rows), max(r["coverage"] for r in rows)],
                   "coverage_recalibrated_range": [min(r["coverage_recalibrated"] for r in rows),
                                                   max(r["coverage_recalibrated"] for r in rows)]},
               "rows": rows}
    json.dump(summary, open("results/zero_shot.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in summary.items() if k != "rows"}, indent=1))

    r1 = [r for r in rows if r["noise"] == 1.0]
    y = np.arange(len(r1))
    fig, ax = plt.subplots(1, 2, figsize=(12, 3.9))
    ax[0].barh(y - 0.2, [np.mean(r["gpa_mae"][1:]) for r in r1], 0.4, color="#2D5DA1", label="GPA")
    ax[0].barh(y + 0.2, [np.mean(r["hybrid_mae"][1:]) for r in r1], 0.4, color="#059669", label="Hybrid (never trained on these)")
    ax[0].axvline(summary["in_distribution_noise1"]["hybrid_strain_mae_mean"], color="k", ls="--", lw=1,
                  label="hybrid, average on its training pairs")
    ax[0].set_yticks(y); ax[0].set_yticklabels([f"{r['pair']} ({r['mismatch_pct']:.1f}%)" for r in r1])
    ax[0].invert_yaxis(); ax[0].set_xlabel("process-strain mean abs. error (%), noise 1.0")
    ax[0].set_title("Unseen JARVIS pairs: accuracy"); ax[0].legend(fontsize=8, loc="lower right")
    for nz, mk in zip(NOISES, ["s", "D"]):
        rr = [r for r in rows if r["noise"] == nz]
        ax[1].plot([r["coverage"] for r in rr], y, mk, mfc="none", color="#B2343C",
                   label=f"training calibration, noise {nz}")
        ax[1].plot([r["coverage_recalibrated"] for r in rr], y, mk, color="#059669",
                   label=f"recalibrated on simulated pair, noise {nz}")
    ax[1].axvline(0.9, color="k", ls="--", lw=1); ax[1].set_xlim(0.5, 1.0)
    ax[1].set_yticks(y); ax[1].set_yticklabels([r["pair"] for r in r1]); ax[1].invert_yaxis()
    ax[1].set_title("Unseen pairs: coverage of 90% intervals"); ax[1].legend(fontsize=7, loc="lower left")
    plt.tight_layout(); plt.savefig("figures/zero_shot.png", dpi=150)
    print("saved figures/zero_shot.png")
