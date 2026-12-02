"""
Screen every hexagonal 2D monolayer pair in the JARVIS-DFT 2D database as a
moire strain sensor.

Data: JARVIS-DFT 2D (OptB88vdW), ColabFit release on Hugging Face
(colabfit/JARVIS_DFT_2D_3_12_2021; cite Choudhary et al., ColabFit 2023,
https://doi.org/10.60732/8a437fac and npj Comput. Mater. 6, 173 (2020)).
The raw parquet is downloaded to data/ (not committed); the derived tables in
results/ are.

    python scripts/jarvis_screening.py

Outputs
  results/jarvis_hex_monolayers.csv   one row per hexagonal formula (lowest formation energy)
  results/jarvis_pair_screening.csv   all pairs whose aligned moire is imageable
  results/jarvis_validation.json      JARVIS vs literature lattice constants
  figures/jarvis_screening.png
"""
import os, sys, json, itertools, urllib.request
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from moiremap.materials import LATTICE, moire_period

URL = ("https://huggingface.co/datasets/colabfit/JARVIS_DFT_2D_3_12_2021/"
       "resolve/main/co/co_0.parquet")
RAW = "data/jarvis2d/co_0.parquet"
L_MIN, L_MAX = 5.5, 35.0                      # imageable aligned moire periods (nm)
TMD_METALS = {"Mo", "W", "Hf", "Zr", "Ti", "Pt", "Pd", "Sn", "Nb", "Ta", "Re", "V", "Cr"}
CHALCOGENS = {"S", "Se", "Te"}


def load_monolayers():
    if not os.path.exists(RAW):
        os.makedirs(os.path.dirname(RAW), exist_ok=True)
        urllib.request.urlretrieve(URL, RAW)
    df = pd.read_parquet(RAW)
    rows = []
    for _, r in df.iterrows():
        c = np.stack(r["cell"])
        a, b = np.linalg.norm(c[0]), np.linalg.norm(c[1])
        g = np.degrees(np.arccos(np.dot(c[0], c[1]) / (a * b)))
        if abs(a - b) / a > 1e-3 or min(abs(g - 120), abs(g - 60)) > 0.5:
            continue                                     # keep hexagonal cells only
        rows.append({"formula": r["chemical_formula_reduced"], "a_A": round(a, 4),
                     "nsites": int(r["nsites"]), "gap_eV_optb88": float(r["electronic_band_gap"]),
                     "formation_energy_eV": float(r["formation_energy"]),
                     "elements": " ".join(sorted(r["elements"])), "jarvis_name": r["names"][0]})
    t = pd.DataFrame(rows).sort_values("formation_energy_eV")
    return t.drop_duplicates("formula").sort_values("formula").reset_index(drop=True)


def pretty(formula, fam):
    """Hill-ordered formula -> conventional name (metal first for TMDs)."""
    import re
    if fam == "graphene":
        return "graphene"
    if fam == "hBN":
        return "hBN"
    if fam == "TMD":
        parts = re.findall(r"([A-Z][a-z]?)(\d*)", formula)
        parts.sort(key=lambda t: t[0] in CHALCOGENS)
        return "".join(e + n for e, n in parts)
    return formula


def family(elems):
    e = set(elems.split())
    if e == {"C"}:
        return "graphene"
    if e == {"B", "N"}:
        return "hBN"
    if len(e) == 2 and e & TMD_METALS and e & CHALCOGENS:
        return "TMD"
    return "other"


if __name__ == "__main__":
    os.makedirs("results", exist_ok=True); os.makedirs("figures", exist_ok=True)
    mono = load_monolayers()
    mono["family"] = mono.elements.map(family)
    mono["name"] = [pretty(f, fa) for f, fa in zip(mono.formula, mono.family)]
    mono.to_csv("results/jarvis_hex_monolayers.csv", index=False)
    print(f"{len(mono)} unique hexagonal monolayers "
          f"({(mono.gap_eV_optb88 > 0.1).sum()} with OptB88vdW gap > 0.1 eV)")

    # ---- validation against the literature constants used elsewhere ----
    val = {}
    for key in ["MoS2", "WS2", "MoSe2", "WSe2", "graphene", "hBN"]:
        m = mono[mono.name == key]
        if len(m):
            aj, al = float(m.a_A.iloc[0]), LATTICE[key]["a"]
            val[key] = {"jarvis_A": aj, "literature_A": al, "diff_pct": round(100 * (aj / al - 1), 2)}
        else:
            val[key] = {"jarvis_A": None, "literature_A": LATTICE[key]["a"], "note": "not in this release"}
    from moiremap.materials import PAIRS
    for x, y in PAIRS:
        if val[x]["jarvis_A"] and val[y]["jarvis_A"]:
            lo, hi = sorted([x, y], key=lambda k: LATTICE[k]["a"])
            val[f"{lo}/{hi} mismatch"] = {
                "jarvis_pct": round(100 * (val[hi]["jarvis_A"] / val[lo]["jarvis_A"] - 1), 2),
                "literature_pct": round(100 * (LATTICE[hi]["a"] / LATTICE[lo]["a"] - 1), 2)}
    json.dump(val, open("results/jarvis_validation.json", "w"), indent=1)
    print(json.dumps(val, indent=1))

    # ---- all pairs ----
    rec = mono.to_dict("records")
    pairs = []
    for x, y in itertools.combinations(rec, 2):
        (p, ap), (q, aq) = sorted([(x, x["a_A"]), (y, y["a_A"])], key=lambda t: t[1])
        mism = aq / ap - 1
        if mism <= 0:
            continue
        L0 = moire_period(ap, aq, 0) / 10
        if not (L_MIN <= L0 <= L_MAX):
            continue
        amp = 100 * (moire_period(ap, aq * 1.001, 0) / 10 / L0 - 1)
        semi = p["gap_eV_optb88"] > 0.1 and q["gap_eV_optb88"] > 0.1
        fams = sorted([p["family"], q["family"]])
        pairs.append({"pair": f"{p['name']}/{q['name']}", "a1_A": ap, "a2_A": aq,
                      "mismatch_pct": round(100 * mism, 3), "period_aligned_nm": round(L0, 2),
                      "period_change_per_0.1pct_pct": round(amp, 2),
                      "amplification_x": round(abs(amp) / 0.1, 1),
                      "both_semiconducting": semi,
                      "both_TMD": fams == ["TMD", "TMD"],
                      "families": "/".join(fams),
                      "max_formation_energy_eV": round(max(p["formation_energy_eV"], q["formation_energy_eV"]), 3)})
    P = pd.DataFrame(pairs).sort_values("amplification_x", ascending=False)
    P.to_csv("results/jarvis_pair_screening.csv", index=False)
    n_all = len(mono) * (len(mono) - 1) // 2
    print(f"{n_all} pairs total, {len(P)} with an imageable aligned moire, "
          f"{P.both_semiconducting.sum()} of them semiconductor/semiconductor, "
          f"{P.both_TMD.sum()} TMD/TMD")
    cols = ["pair", "mismatch_pct", "period_aligned_nm", "amplification_x", "families"]
    print("top semiconductor pairs:\n", P[P.both_semiconducting][cols].head(8).to_string(index=False))
    print("top TMD/TMD pairs:\n", P[P.both_TMD & P.both_semiconducting][cols].head(12).to_string(index=False))

    # ---- figure ----
    fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.4))
    for lab, msk, col, s in [("other pairs", ~P.both_semiconducting, "0.75", 6),
                             ("semiconductor / semiconductor", P.both_semiconducting & ~P.both_TMD, "#2D5DA1", 9),
                             ("TMD / TMD", P.both_TMD, "#B2343C", 14)]:
        ax[0].scatter(P.mismatch_pct[msk], P.period_aligned_nm[msk], s=s, c=col, label=f"{lab} ({msk.sum()})")
    ax[0].set_xscale("log"); ax[0].set_xlabel("lattice mismatch (%)"); ax[0].set_ylabel("aligned moiré period (nm)")
    ax[0].set_title(f"{len(P)} imageable heterobilayers from JARVIS-DFT 2D"); ax[0].legend(fontsize=8)
    S = P[P.both_semiconducting]
    ax[1].hist(S.amplification_x, bins=40, color="#2D5DA1")
    ax[1].set_xlabel("strain amplification (period change / strain)"); ax[1].set_ylabel("semiconductor pairs")
    ax[1].set_title("How strongly each stack's moiré amplifies strain")
    plt.tight_layout(); plt.savefig("figures/jarvis_screening.png", dpi=150)
    print("saved figures/jarvis_screening.png")
