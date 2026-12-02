"""
Screen process-relevant 2D heterobilayers using real lattice constants:
mismatch, moire period vs twist, and how strongly the moire amplifies
process-induced strain (growth, transfer, ALD encapsulation).

    python scripts/hetero_screening.py
"""
import os, sys, csv, itertools, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from moiremap.materials import (LATTICE, PAIRS, MOCVD_WS2_WSE2, pair, moire_period,
                                check_against_experiment)

if __name__ == "__main__":
    os.makedirs("figures", exist_ok=True); os.makedirs("results", exist_ok=True)
    print(f"graphene/hBN aligned period {check_against_experiment():.2f} nm (measured ~14 nm)")

    rows = []
    for a, b in itertools.combinations(LATTICE, 2):
        n1, a1, n2, a2, d = pair(a, b)
        mism = a2 / a1 - 1
        L0 = moire_period(a1, a2, 0) / 10
        L1 = moire_period(a1, a2, 1) / 10
        # +0.1 % biaxial strain on the larger-lattice layer (e.g. from ALD capping)
        L0s = moire_period(a1, a2 * 1.001, 0) / 10
        L1s = moire_period(a1, a2 * 1.001, 1) / 10
        rows.append({"pair": f"{n1}/{n2}", "a1_A": a1, "a2_A": a2,
                     "mismatch_pct": round(100 * mism, 2),
                     "period_aligned_nm": round(L0, 2), "period_1deg_nm": round(L1, 2),
                     "period_change_per_0.1pct_strain_aligned_pct": round(100 * (L0s / L0 - 1), 2),
                     "period_change_per_0.1pct_strain_1deg_pct": round(100 * (L1s / L1 - 1), 2),
                     "moire_resolvable_first_order": bool(mism < 0.06),
                     "studied": (a, b) in PAIRS or (b, a) in PAIRS})
    with open("results/hetero_screening.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

    # MOCVD case: relaxed (database) vs measured lattice constants
    m = MOCVD_WS2_WSE2
    L_relaxed = moire_period(LATTICE["WS2"]["a"], LATTICE["WSe2"]["a"], 0) / 10
    L_mocvd = moire_period(m["WS2"], m["WSe2"], 0) / 10
    case = {"WS2/WSe2 aligned period, relaxed lattice constants (nm)": round(L_relaxed, 2),
            "WS2/WSe2 aligned period, MOCVD-measured lattice constants (nm)": round(L_mocvd, 2),
            "relative change (%)": round(100 * (L_mocvd / L_relaxed - 1), 1),
            "lattice-constant change of WS2 (%)": round(100 * (m["WS2"] / LATTICE["WS2"]["a"] - 1), 2),
            "source": m["src"]}
    json.dump({"pairs": rows, "mocvd_case": case}, open("results/hetero_screening.json", "w"), indent=1)

    # ---- figure ----
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.3))
    th = np.linspace(0, 3, 300)
    for a, b in PAIRS:
        n1, a1, n2, a2, d = pair(a, b)
        ax[0].plot(th, moire_period(a1, a2, th) / 10, lw=2, label=f"{n1}/{n2} ({100*(a2/a1-1):.1f}%)")
    ax[0].axhspan(5.5, 40, color="0.92", zorder=0)
    ax[0].text(2.05, 33, "resolvable in a\n128 px, 120 nm image", fontsize=8, color="0.35")
    ax[0].set_ylim(0, 45); ax[0].set_xlabel("twist angle (deg)"); ax[0].set_ylabel("moiré period (nm)")
    ax[0].set_title("Moiré period from real lattice constants"); ax[0].legend(fontsize=8)

    studied = [r for r in rows if r["studied"]]
    names = [r["pair"] for r in studied]
    y = np.arange(len(names))
    ax[1].barh(y - 0.18, [abs(r["period_change_per_0.1pct_strain_aligned_pct"]) for r in studied],
               0.36, label="aligned (0°)", color="#2D5DA1")
    ax[1].barh(y + 0.18, [abs(r["period_change_per_0.1pct_strain_1deg_pct"]) for r in studied],
               0.36, label="1° twist", color="#B2343C")
    ax[1].axvline(0.1, color="k", ls="--", lw=1)
    ax[1].text(0.115, -0.75, "direct lattice change (0.1%)", fontsize=8)
    ax[1].set_yticks(y); ax[1].set_yticklabels(names); ax[1].set_xscale("log")
    ax[1].set_xlabel("moiré period change for 0.1% strain in one layer (%)")
    ax[1].set_title("Moiré as a strain amplifier"); ax[1].legend(fontsize=8, loc="lower right")
    plt.tight_layout(); plt.savefig("figures/hetero_screening.png", dpi=150)

    for r in studied:
        print(f"{r['pair']:14s} mismatch {r['mismatch_pct']:5.2f}%  L0 {r['period_aligned_nm']:6.2f} nm  "
              f"L(1°) {r['period_1deg_nm']:5.2f} nm  dL/L per 0.1% strain: aligned "
              f"{r['period_change_per_0.1pct_strain_aligned_pct']:+.2f}%  1° "
              f"{r['period_change_per_0.1pct_strain_1deg_pct']:+.2f}%")
    print(json.dumps(case, indent=1))
