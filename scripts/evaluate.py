"""
Benchmark GPA vs U-Net vs Hybrid (GPA + U-Net-learned residual correction) across noise
levels, and calibrate the networks' uncertainty with split / Mondrian conformal.

    python scripts/evaluate.py

Writes results/benchmark.json and figures/{accuracy_vs_noise, coverage,
headline, disorder_recovery}.png
"""
import os, sys, json
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from moiremap.simulate import make_dataset, make_example, T_MEAN, T_STD, TARGET_NAMES
from moiremap.gpa import gpa
from moiremap.unet import MoireUNet, gpa_channels
from moiremap.conformal import Conformal

torch.set_num_threads(2)
NOISES = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25]
N_TEST = 80
ALPHA = 0.1
B = 16                         # border (px) excluded from "interior" metrics
SIGMAS = [1.5, 2.0, 2.5, 3.0, 4.0]
inner = (slice(None), slice(None), slice(B, -B), slice(B, -B))


def load(path, in_ch, residual=False):
    m = MoireUNet(in_ch=in_ch, residual=residual)
    m.load_state_dict(torch.load(path))
    return m.eval()


NETS = {"U-Net": (load("results/unet.pt", 1), lambda X: X),
        "Hybrid": (load("results/hybrid_res.pt", 5, residual=True), lambda X: gpa_channels(X[:, 0]))}
# (results/hybrid.pt = plain concatenation hybrid; see results/ablation_concat_hybrid.json)
COLORS = {"GPA": "#2563eb", "U-Net": "#f59e0b", "Hybrid": "#059669"}


def net_predict(name, X):
    model, prep = NETS[name]
    Z = prep(X)
    mus, sds = [], []
    with torch.no_grad():
        for i in range(0, len(Z), 20):
            mu, lv = model(torch.tensor(Z[i:i+20]))
            mus.append(mu.numpy()); sds.append((0.5 * lv).exp().numpy())
    mu = np.concatenate(mus) * T_STD[None, :, None, None] + T_MEAN[None, :, None, None]
    sd = np.concatenate(sds) * T_STD[None, :, None, None]
    return mu, sd


def gpa_predict(X, sigma):
    return np.stack([gpa(x[0], sigma) for x in X])


def mae(P, Y, region=inner):
    return np.abs(P - Y)[region].mean((0, 2, 3))


if __name__ == "__main__":
    os.makedirs("figures", exist_ok=True)
    res = {"alpha": ALPHA, "border_px": B, "noise_levels": NOISES, "n_test_per_level": N_TEST}

    # ---- conformal calibration on held-out images (random noise, like training) ----
    Xc, Yc = make_dataset(1000, seed=3)
    conf = {}
    for name in NETS:
        mu_c, sd_c = net_predict(name, Xc)
        conf[name] = {"marginal": Conformal(ALPHA, 1).fit(Yc, mu_c, sd_c, Xc[:, 0], inner),
                      "mondrian": Conformal(ALPHA, 5).fit(Yc, mu_c, sd_c, Xc[:, 0], inner)}
        res[f"{name}_q_marginal"] = conf[name]["marginal"].q.round(4).tolist()
        res[f"{name}_q_mondrian"] = conf[name]["mondrian"].q.round(4).tolist()

    rows = []
    for nz in NOISES:
        Xv, Yv = make_dataset(25, seed=int(500 + 100 * nz), noise=nz)
        best = min(SIGMAS, key=lambda s: mae(gpa_predict(Xv, s), Yv)[0])
        X, Y = make_dataset(N_TEST, seed=int(900 + 100 * nz), noise=nz)
        Pg = gpa_predict(X, best)
        row = {"noise": nz, "gpa_sigma": best,
               "mae_interior": {"GPA": mae(Pg, Y).round(5).tolist()},
               "mae_full": {"GPA": mae(Pg, Y, np.s_[:]).round(5).tolist()},
               "disorder_std_true": Y[:, 0, B:-B, B:-B].std((1, 2)).round(5).tolist(),
               "disorder_std": {"GPA": Pg[:, 0, B:-B, B:-B].std((1, 2)).round(5).tolist()}}
        for name in NETS:
            mu, sd = net_predict(name, X)
            err = np.abs(Y - mu)
            row["mae_interior"][name] = mae(mu, Y).round(5).tolist()
            row["mae_full"][name] = mae(mu, Y, np.s_[:]).round(5).tolist()
            row["disorder_std"][name] = mu[:, 0, B:-B, B:-B].std((1, 2)).round(5).tolist()
            cov = {"gaussian": (err <= 1.645 * sd)[inner].mean((0, 2, 3))}
            wid = {}
            for kind in ["marginal", "mondrian"]:
                qm = conf[name][kind].multipliers(X[:, 0])[:, :, None, None]
                cov[kind] = (err <= qm * sd)[inner].mean((0, 2, 3))
                wid[kind] = (2 * qm * sd)[inner].mean((0, 2, 3))
            row[f"{name}_coverage"] = {k: v.round(4).tolist() for k, v in cov.items()}
            row[f"{name}_interval_width"] = {k: v.round(5).tolist() for k, v in wid.items()}
        rows.append(row)
        m = row["mae_interior"]
        print(f"noise {nz:.2f} | twist MAE (deg) GPA {m['GPA'][0]:.4f} U-Net {m['U-Net'][0]:.4f} "
              f"Hybrid {m['Hybrid'][0]:.4f} | eyy MAE (%) GPA {m['GPA'][2]:.4f} U-Net "
              f"{m['U-Net'][2]:.4f} Hybrid {m['Hybrid'][2]:.4f} | Hybrid coverage: gauss "
              f"{np.mean(row['Hybrid_coverage']['gaussian']):.3f} marginal "
              f"{np.mean(row['Hybrid_coverage']['marginal']):.3f} mondrian "
              f"{np.mean(row['Hybrid_coverage']['mondrian']):.3f}", flush=True)
    res["rows"] = rows
    json.dump(res, open("results/benchmark.json", "w"), indent=1)

    # ---- figure: accuracy vs noise ----
    fig, ax = plt.subplots(1, 4, figsize=(16, 3.6))
    for c in range(4):
        for name, mk in [("GPA", "o-"), ("U-Net", "s-"), ("Hybrid", "D-")]:
            ax[c].plot(NOISES, [r["mae_interior"][name][c] for r in rows], mk,
                       color=COLORS[name], label=name if name != "GPA" else "GPA (tuned)")
        ax[c].set_title(TARGET_NAMES[c]); ax[c].set_xlabel("noise level"); ax[c].set_ylim(bottom=0)
    ax[0].set_ylabel("mean absolute error"); ax[0].legend()
    plt.tight_layout(); plt.savefig("figures/accuracy_vs_noise.png", dpi=150); plt.close()

    # ---- figure: coverage (Hybrid) ----
    fig, ax = plt.subplots(figsize=(5.8, 3.9))
    for kind, mk, lab in [("gaussian", "o-", "raw network σ (±1.645σ)"),
                          ("marginal", "s-", "conformal (marginal)"),
                          ("mondrian", "D-", "conformal (noise-binned)")]:
        ax.plot(NOISES, [np.mean(r["Hybrid_coverage"][kind]) for r in rows], mk, label=lab)
    ax.axhline(1 - ALPHA, color="k", ls="--", lw=1, label="target 90%")
    ax.axvspan(1.2, 1.3, color="0.9", zorder=0)
    ax.text(1.205, 0.765, "beyond\ncalibration\nrange", fontsize=7)
    ax.set_xlabel("noise level"); ax.set_ylabel("fraction of pixels covered")
    ax.set_ylim(0.75, 1.0); ax.legend(loc="lower left", fontsize=8)
    ax.set_title("Are the error bars honest? (Hybrid model)")
    plt.tight_layout(); plt.savefig("figures/coverage.png", dpi=150); plt.close()

    # ---- figure: disorder recovery ----
    fig, ax = plt.subplots(figsize=(5, 4.2))
    r = rows[3]
    for name in ["GPA", "U-Net", "Hybrid"]:
        ax.scatter(r["disorder_std_true"], r["disorder_std"][name], s=12, color=COLORS[name], label=name)
    mx = max(r["disorder_std_true"]) * 1.1
    ax.plot([0, mx], [0, mx], "k--", lw=1)
    ax.set_xlabel("true twist-angle spread (deg)"); ax.set_ylabel("recovered spread (deg)")
    ax.set_title(f"Twist disorder per image (noise {r['noise']})"); ax.legend()
    plt.tight_layout(); plt.savefig("figures/disorder_recovery.png", dpi=150); plt.close()

    # ---- headline figure ----
    rng = np.random.default_rng(2024)
    while True:
        img, Yh = make_example(rng, noise=0.75)
        if Yh[0].std() > 0.05:
            break
    Pg = gpa(img, rows[3]["gpa_sigma"])
    mu, sd = net_predict("Hybrid", img[None, None])
    qh = conf["Hybrid"]["mondrian"].multipliers(img[None])[0, 0]
    vmin, vmax = np.percentile(Yh[0], [1, 99])
    panels = [(img, "moiré image (noise 0.75)", "afmhot", None),
              (Yh[0], "true twist (deg)", "RdBu_r", (vmin, vmax)),
              (Pg[0], "GPA", "RdBu_r", (vmin, vmax)),
              (mu[0, 0], "Hybrid (ours)", "RdBu_r", (vmin, vmax)),
              (qh * sd[0, 0], "90% interval half-width (deg)", "viridis", None),
              (np.abs(mu[0, 0] - Yh[0]), "|error| (deg)", "viridis", None)]
    fig, ax = plt.subplots(1, 6, figsize=(21, 3.8))
    for a, (im, t, cm, lim) in zip(ax, panels):
        h = a.imshow(im, cmap=cm, vmin=lim[0] if lim else None, vmax=lim[1] if lim else None)
        a.set_title(t); a.set_xticks([]); a.set_yticks([])
        plt.colorbar(h, ax=a, fraction=0.046)
    plt.tight_layout(); plt.savefig("figures/headline.png", dpi=150); plt.close()
    print("saved figures + results/benchmark.json")
