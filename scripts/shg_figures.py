"""
Figures for Stage 6 (SHG + moire identifiability). THEORETICAL / SYNTHETIC.

    python scripts/shg_figures.py      # after shg_identifiability.py and shg_fusion.py
"""
import os, sys, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from moiremap import shg

if __name__ == "__main__":
    os.makedirs("figures", exist_ok=True)

    # ---- 1. polarization patterns: what each measurement sees ----
    phi = np.linspace(0, 2 * np.pi, 721)
    th = np.radians(10)
    fig, ax = plt.subplots(1, 4, figsize=(16, 4.4), subplot_kw={"projection": "polar"})
    for t, ls, lab in [(th, "-", "armchair at 10°"), (th + np.pi / 3, "--", "armchair at 70°")]:
        A = shg.linear_amplitudes([t], [1.0], phis=phi)[:, 0]
        ax[0].plot(phi, np.abs(A) ** 2, ls, lw=2, label=lab)
    ax[0].set_title("Monolayer, SHG intensity:\n10° and 70° look identical", fontsize=10)
    ax[0].legend(fontsize=7, loc="lower left", bbox_to_anchor=(-0.15, -0.22))
    for a, t, name in [(ax[1], th, "10°"), (ax[2], th + np.pi / 3, "70°")]:
        A = shg.linear_amplitudes([t], [1.0], phis=phi)[:, 0].real
        a.plot(phi, np.clip(A, 0, None), lw=2, color="#B2343C", label="amplitude > 0")
        a.plot(phi, np.clip(-A, 0, None), lw=2, color="#2D5DA1", label="amplitude < 0")
        a.set_title(f"Monolayer, complex amplitude,\narmchair at {name}", fontsize=10)
    ax[1].legend(fontsize=7, loc="lower left", bbox_to_anchor=(-0.15, -0.22))
    d = np.radians(1.1)
    IR = np.abs(shg.linear_amplitudes([th, th + d], [1.0, 1.0], phis=phi)[:, 0]) ** 2
    IH = np.abs(shg.linear_amplitudes([th, th + np.pi / 3 + d], [1.0, 1.0], phis=phi)[:, 0]) ** 2
    ax[3].plot(phi, IR, lw=2, color="#B2343C", label="R stacking (Δ = 1.1°)")
    ax[3].plot(phi, IH * 100, lw=2, color="#2D5DA1", label=f"H stacking (Δ = 61.1°), ×100")
    ax[3].set_title(f"Bilayer overlap, SHG intensity:\nsame moiré, H is {100*IH.max()/IR.max():.2f}% as bright", fontsize=10)
    ax[3].legend(fontsize=7, loc="lower left", bbox_to_anchor=(-0.15, -0.22))
    for a in ax:
        a.set_yticklabels([]); a.set_xticks(np.radians([0, 60, 120, 180, 240, 300]))
    plt.tight_layout(); plt.savefig("figures/shg_patterns.png", dpi=150, bbox_inches="tight"); plt.close()

    # ---- 2. identifiability matrix: photons needed for 95% correct ----
    res = json.load(open("results/shg_identifiability.json"))
    cols = [("overlap", "intensity"), ("overlap", "circular"), ("overlap", "cans"),
            ("separate", "intensity"), ("separate", "circular"), ("separate", "cans")]
    colnames = ["overlap\nintensity", "overlap\ncircular (CD)", "overlap\ncomplex amp.",
                "monolayers\nintensity", "monolayers\ncircular", "monolayers\ncomplex amp."]
    cases = []
    for r in res["rows"]:
        k = (r["task"], r["case"])
        if k not in cases:
            cases.append(k)
    nice = {"A_R_vs_H": "R vs H stacking", "B_twist_sign": "twist sign (homobilayer)",
            "C_branch_MoS2_WSe2": "point-group branch (MoS2/WSe2)"}
    M = np.full((len(cases), len(cols)), np.nan)
    for r in res["rows"]:
        i = cases.index((r["task"], r["case"])); j = cols.index((r["region"], r["modality"]))
        M[i, j] = r["photons_for_95pct"] if r["photons_for_95pct"] else np.nan
    fig, ax = plt.subplots(figsize=(11, 5.6))
    im = ax.imshow(M, cmap="viridis_r", norm=LogNorm(1e1, 1e8), aspect="auto")
    for i in range(len(cases)):
        for j in range(len(cols)):
            v = M[i, j]
            ax.text(j, i, "not\nidentifiable" if np.isnan(v) else f"10^{int(np.log10(v))}",
                    ha="center", va="center", fontsize=7.5, color="k" if np.isnan(v) or v > 1e4 else "w")
            if np.isnan(v):
                ax.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, color="#eeeeee", zorder=0))
    ax.set_xticks(range(len(cols))); ax.set_xticklabels(colnames, fontsize=8)
    ax.set_yticks(range(len(cases)))
    ax.set_yticklabels([f"{nice[t]}: {c}" for t, c in cases], fontsize=8)
    plt.colorbar(im, ax=ax, label="photons per setting for 95% correct")
    ax.set_title("Which moiré ambiguity each SHG measurement resolves (theory, shot-noise limit;\n10^1 = smallest budget tested)", fontsize=10)
    plt.tight_layout(); plt.savefig("figures/shg_identifiability.png", dpi=150); plt.close()

    # ---- 3. fusion with the moire pipeline ----
    fu = json.load(open("results/shg_fusion.json"))
    S = fu["summary"]; bins = list(S)
    series = [("moiré only (process prior)", lambda s: s["moire_only_prior"], "0.4"),
              ("+ intensity, overlap", lambda s: s["intensity|overlap|phase=0.00|N=1000"], "#94a3b8"),
              ("+ complex amp., overlap, Δφ_mat = 0", lambda s: s["cans|overlap|phase=0.00|N=1000"], "#60a5fa"),
              ("+ complex amp., overlap, Δφ_mat = π/4", lambda s: s["cans|overlap|phase=0.79|N=1000"], "#2D5DA1"),
              ("+ intensity, separate monolayers", lambda s: s["intensity|separate|phase=0.00|N=1000"], "#059669")]
    fig, ax = plt.subplots(figsize=(10, 4))
    x = np.arange(len(bins)); w = 0.16
    for k, (lab, f, c) in enumerate(series):
        ax.bar(x + (k - 2) * w, [f(S[b]) for b in bins], w, label=lab, color=c)
    ax.axvspan(-0.5, 0.5, color="#f1f5f9", zorder=0)
    ax.text(0, 1.04, f"mostly inside the Stage-4\nwindow (|twist| ≤ {fu['window_twist_max_deg']:.2f}°)",
            ha="center", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels([f"|twist| {b}\n(n = {S[b]['n']})" for b in bins])
    ax.set_ylim(0, 1.2); ax.set_ylabel("correct branch chosen")
    ax.set_title(f"MoS2/WSe2, simulated noisy moiré + simulated SHG (10^3 photons/setting)")
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3, frameon=False)
    plt.tight_layout(); plt.savefig("figures/shg_fusion.png", dpi=150, bbox_inches="tight"); plt.close()
    print("saved figures/shg_patterns.png, shg_identifiability.png, shg_fusion.png")
