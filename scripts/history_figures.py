"""
Figures for HISTORY.md: what earlier stages of the project looked like, so
results are recorded rather than overwritten.

Sources:
  results/benchmark.json            final 3-way benchmark (also holds the plain U-Net's
                                    numbers and its uncalibrated / calibrated coverage)
  results/ablation_concat_hybrid.json  the first, plain-concatenation hybrid
  LOGGED below                      numbers printed during development (from the run
                                    logs at the time) for the GPA heterobilayer fixes

    python scripts/history_figures.py
"""
import os, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = "figures/history"
NAMES = ["twist (deg)", "e_xx (%)", "e_yy (%)", "e_xy (%)"]

# GPA on heterobilayers: mean interior twist error (deg) per pair after each fix,
# as printed during development (stage 4).
LOGGED_GPA_HETERO = {
    "pairs": ["graphene/hBN", "MoS2/WSe2", "WS2/WSe2", "MoS2/MoSe2", "WS2/MoSe2", "MoS2/WS2"],
    "v1: no twist limit": [0.4831, 0.4144, 1.0098, 0.6177, 0.8149, 0.0112],
    "v2: limit from nominal mismatch": [0.0098, 0.2253, 0.4205, 0.1532, 0.3382, 0.0095],
    "v3: limit from actual mismatch": [0.2013, 0.1375, 0.2398, 0.0102, 0.1120, 0.0099],
    "v4: + process-window prior": [0.0116, 0.0126, 0.0110, 0.0102, 0.0092, 0.0099],
}

if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    b = json.load(open("results/benchmark.json"))
    a = json.load(open("results/ablation_concat_hybrid.json"))
    N = b["noise_levels"]

    # stage 3a: first ML result, plain U-Net vs GPA
    fig, ax = plt.subplots(1, 4, figsize=(16, 3.5))
    for c in range(4):
        ax[c].plot(N, [r["mae_interior"]["GPA"][c] for r in b["rows"]], "o-", color="#2D5DA1", label="GPA")
        ax[c].plot(N, [r["mae_interior"]["U-Net"][c] for r in b["rows"]], "s-", color="#f59e0b", label="U-Net")
        ax[c].set_title(NAMES[c]); ax[c].set_xlabel("noise level"); ax[c].set_ylim(bottom=0)
    ax[0].set_ylabel("mean abs. error"); ax[0].legend()
    fig.suptitle("Stage 3a: first neural network vs GPA. Note the flat, large e_yy error.", y=1.02)
    plt.tight_layout(); plt.savefig(f"{OUT}/stage3a_unet_vs_gpa.png", dpi=130, bbox_inches="tight"); plt.close()

    # stage 3b: are the U-Net's error bars honest? raw vs marginal vs noise-binned
    fig, ax = plt.subplots(figsize=(6, 3.8))
    for kind, mk, lab in [("gaussian", "o-", "raw network σ"), ("marginal", "s-", "conformal, one calibration"),
                          ("mondrian", "D-", "conformal, per noise level")]:
        ax.plot(N, [np.mean(r["U-Net_coverage"][kind]) for r in b["rows"]], mk, label=lab)
    ax.axhline(0.9, color="k", ls="--", lw=1, label="target 90%")
    ax.set_ylim(0.75, 1.0); ax.set_xlabel("noise level"); ax.set_ylabel("coverage of 90% intervals")
    ax.set_title("Stage 3b: calibrating the U-Net's error bars"); ax.legend(fontsize=8)
    plt.tight_layout(); plt.savefig(f"{OUT}/stage3b_coverage_unet.png", dpi=130); plt.close()

    # stage 3c: first hybrid (concatenation) vs final hybrid (residual)
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
    for i, c in enumerate([0, 2]):
        ax[i].plot(N, [r["mae_interior"]["GPA"][c] for r in b["rows"]], "o-", color="#2D5DA1", label="GPA")
        ax[i].plot(N, [r["mae_interior"]["U-Net"][c] for r in b["rows"]], "s-", color="#f59e0b", label="U-Net")
        ax[i].plot(N, [r["mae_interior"]["Hybrid"][c] for r in a["rows"]], "^--", color="#9333ea",
                   label="hybrid v1: GPA maps as extra input")
        ax[i].plot(N, [r["mae_interior"]["Hybrid"][c] for r in b["rows"]], "D-", color="#059669",
                   label="hybrid v2: learn a correction to GPA")
        ax[i].set_title(NAMES[c]); ax[i].set_xlabel("noise level"); ax[i].set_ylim(bottom=0)
    ax[0].set_ylabel("mean abs. error"); ax[1].legend(fontsize=8)
    fig.suptitle("Stage 3c: two ways to combine physics and learning", y=1.02)
    plt.tight_layout(); plt.savefig(f"{OUT}/stage3c_hybrid_versions.png", dpi=130, bbox_inches="tight"); plt.close()

    # stage 4: fixing GPA on heterobilayers
    L = LOGGED_GPA_HETERO
    fig, ax = plt.subplots(figsize=(9, 3.8))
    x = np.arange(len(L["pairs"])); w = 0.2
    for i, (k, v) in enumerate([(k, v) for k, v in L.items() if k != "pairs"]):
        ax.bar(x + (i - 1.5) * w, v, w, label=k)
    ax.set_yscale("log"); ax.set_xticks(x); ax.set_xticklabels(L["pairs"], fontsize=8)
    ax.set_ylabel("GPA twist error (deg, log)"); ax.legend(fontsize=8)
    ax.set_title("Stage 4: each fix to GPA on real heterobilayers")
    plt.tight_layout(); plt.savefig(f"{OUT}/stage4_gpa_fixes.png", dpi=130); plt.close()
    print("saved", sorted(os.listdir(OUT)))
