"""
Benchmark: U-Net vs GPA across noise levels + conformal calibration of the
U-Net's uncertainty.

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
from moiremap.unet import MoireUNet
from moiremap.conformal import Conformal

torch.set_num_threads(2)
NOISES = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25]
N_TEST = 80
ALPHA = 0.1
B = 16                         # border (px) excluded from "interior" metrics
SIGMAS = [1.5, 2.0, 2.5, 3.0, 4.0]
inner = (slice(None), slice(None), slice(B, -B), slice(B, -B))

model = MoireUNet()
model.load_state_dict(torch.load("results/unet.pt"))
model.eval()


def unet_predict(X):
    mus, sds = [], []
    with torch.no_grad():
        for i in range(0, len(X), 20):
            mu, lv = model(torch.tensor(X[i:i+20]))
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
    res = {"alpha": ALPHA, "border_px": B, "noise_levels": NOISES}

    # ---- conformal calibration (random noise levels, like training) ----
    Xc, Yc = make_dataset(1000, seed=3)
    mu_c, sd_c = unet_predict(Xc)
    scores = (np.abs(Yc - mu_c) / sd_c)[inner]                 # (n, 4, h, w)
    scores = np.moveaxis(scores, 1, 0).reshape(4, -1)
    n_cal = scores.shape[1]
    qlev = min(1.0, np.ceil((n_cal + 1) * (1 - ALPHA)) / n_cal)
    q = np.quantile(scores, qlev, axis=1)                      # per channel
    res["conformal_q"] = q.round(4).tolist()
    res["gaussian_z"] = 1.645
    print("conformal multipliers q (vs Gaussian 1.645):", q.round(3))
    mond = Conformal(ALPHA, n_bins=5).fit(Yc, mu_c, sd_c, Xc[:, 0], inner)
    res["mondrian_q"] = mond.q.round(4).tolist()
    print("Mondrian q per noise bin (twist channel):", mond.q[:, 0].round(3))

    rows = []
    for nz in NOISES:
        # tune GPA mask width on a separate validation set at this noise level
        Xv, Yv = make_dataset(25, seed=int(500 + 100 * nz), noise=nz)
        best = min(SIGMAS, key=lambda s: mae(gpa_predict(Xv, s), Yv)[0])
        X, Y = make_dataset(N_TEST, seed=int(900 + 100 * nz), noise=nz)
        Pg = gpa_predict(X, best)
        mu, sd = unet_predict(X)
        err = np.abs(Y - mu)
        cov_conf = (err <= q[None, :, None, None] * sd)[inner].mean((0, 2, 3))
        cov_gaus = (err <= 1.645 * sd)[inner].mean((0, 2, 3))
        width = (2 * q[None, :, None, None] * sd)[inner].mean((0, 2, 3))
        qm = mond.multipliers(X[:, 0])[:, :, None, None]
        cov_mond = (err <= qm * sd)[inner].mean((0, 2, 3))
        width_mond = (2 * qm * sd)[inner].mean((0, 2, 3))
        # how well each method recovers the *amount* of twist disorder per image
        true_std = Y[:, 0, B:-B, B:-B].std((1, 2))
        row = {"noise": nz, "gpa_sigma": best,
               "gpa_mae_interior": mae(Pg, Y).round(5).tolist(),
               "unet_mae_interior": mae(mu, Y).round(5).tolist(),
               "gpa_mae_full": mae(Pg, Y, np.s_[:]).round(5).tolist(),
               "unet_mae_full": mae(mu, Y, np.s_[:]).round(5).tolist(),
               "coverage_conformal": cov_conf.round(4).tolist(),
               "coverage_gaussian": cov_gaus.round(4).tolist(),
               "interval_width": width.round(5).tolist(),
               "coverage_mondrian": cov_mond.round(4).tolist(),
               "interval_width_mondrian": width_mond.round(5).tolist(),
               "disorder_std_true": true_std.tolist(),
               "disorder_std_gpa": Pg[:, 0, B:-B, B:-B].std((1, 2)).tolist(),
               "disorder_std_unet": mu[:, 0, B:-B, B:-B].std((1, 2)).tolist()}
        rows.append(row)
        print(f"noise {nz:.2f} | twist MAE (deg) GPA {row['gpa_mae_interior'][0]:.4f} "
              f"U-Net {row['unet_mae_interior'][0]:.4f} | exy MAE (%) GPA "
              f"{row['gpa_mae_interior'][3]:.4f} U-Net {row['unet_mae_interior'][3]:.4f} | "
              f"coverage gauss {cov_gaus.mean():.3f} conf {cov_conf.mean():.3f} mondrian {cov_mond.mean():.3f}", flush=True)
    res["rows"] = rows
    json.dump(res, open("results/benchmark.json", "w"), indent=1)

    # ---- figure: accuracy vs noise ----
    fig, ax = plt.subplots(1, 4, figsize=(16, 3.6))
    for c in range(4):
        ax[c].plot(NOISES, [r["gpa_mae_interior"][c] for r in rows], "o-", label="GPA (tuned)")
        ax[c].plot(NOISES, [r["unet_mae_interior"][c] for r in rows], "s-", label="U-Net")
        ax[c].set_title(TARGET_NAMES[c]); ax[c].set_xlabel("noise level")
        ax[c].set_ylim(bottom=0)
    ax[0].set_ylabel("mean abs. error"); ax[0].legend()
    plt.tight_layout(); plt.savefig("figures/accuracy_vs_noise.png", dpi=150); plt.close()

    # ---- figure: coverage ----
    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    ax.plot(NOISES, [np.mean(r["coverage_gaussian"]) for r in rows], "o-", label="raw network σ (±1.645σ)")
    ax.plot(NOISES, [np.mean(r["coverage_conformal"]) for r in rows], "s-", label="conformal (marginal)")
    ax.plot(NOISES, [np.mean(r["coverage_mondrian"]) for r in rows], "D-", label="conformal (noise-binned)")
    ax.axvspan(1.2, 1.3, color="0.9", zorder=0)
    ax.text(1.21, 0.53, "beyond\ncalibration\nrange", fontsize=7)
    ax.axhline(1 - ALPHA, color="k", ls="--", lw=1, label="target 90%")
    ax.set_xlabel("noise level"); ax.set_ylabel("fraction of pixels covered")
    ax.set_ylim(0.5, 1.0); ax.legend(); ax.set_title("Are the error bars honest?")
    plt.tight_layout(); plt.savefig("figures/coverage.png", dpi=150); plt.close()

    # ---- figure: disorder recovery ----
    fig, ax = plt.subplots(figsize=(5, 4.2))
    r = rows[2]
    ax.scatter(r["disorder_std_true"], r["disorder_std_gpa"], s=12, label="GPA")
    ax.scatter(r["disorder_std_true"], r["disorder_std_unet"], s=12, label="U-Net")
    m = max(r["disorder_std_true"]) * 1.1
    ax.plot([0, m], [0, m], "k--", lw=1)
    ax.set_xlabel("true twist-angle spread (deg)"); ax.set_ylabel("recovered spread (deg)")
    ax.set_title(f"Twist disorder per image (noise {r['noise']})"); ax.legend()
    plt.tight_layout(); plt.savefig("figures/disorder_recovery.png", dpi=150); plt.close()

    # ---- headline figure ----
    rng = np.random.default_rng(2024)
    while True:
        img, Yh = make_example(rng, noise=0.75)
        if Yh[0].std() > 0.05:
            break
    best = rows[3]["gpa_sigma"]
    Pg = gpa(img, best)
    mu, sd = unet_predict(img[None, None])
    mu, sd = mu[0], sd[0]
    vmin, vmax = np.percentile(Yh[0], [1, 99])
    panels = [(img, "moiré image (noise 0.75)", "afmhot", None),
              (Yh[0], "true twist (deg)", "RdBu_r", (vmin, vmax)),
              (Pg[0], "GPA twist", "RdBu_r", (vmin, vmax)),
              (mu[0], "U-Net twist", "RdBu_r", (vmin, vmax)),
              (mond.multipliers(img[None])[0, 0] * sd[0], "U-Net 90% interval half-width", "viridis", None),
              (np.abs(mu[0] - Yh[0]), "U-Net |error|", "viridis", None)]
    fig, ax = plt.subplots(1, 6, figsize=(21, 3.8))
    for a, (im, t, cm, lim) in zip(ax, panels):
        h = a.imshow(im, cmap=cm, vmin=lim[0] if lim else None, vmax=lim[1] if lim else None)
        a.set_title(t); a.set_xticks([]); a.set_yticks([])
        plt.colorbar(h, ax=a, fraction=0.046)
    plt.tight_layout(); plt.savefig("figures/headline.png", dpi=150); plt.close()
    print("saved figures + results/benchmark.json")
