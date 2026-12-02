"""
Stage 6c: combine the moire prior and the SHG likelihood in one Bayesian branch choice.

THEORETICAL / SYNTHETIC. Same setting as scripts/shg_fusion.py (MoS2/WSe2, twist up to
3 deg, noise 0.5, R stacking assumed), but every rule is scored on the same draws:

  moire, window prior   Stage-4 rule: Gaussian process window (twist scale 0.94 deg)
  moire, flat prior     uniform over the plausible process window (matches the simulated
                        population: |twist| <= 3 deg); ties broken at random
  SHG only              max SHG profile likelihood over plausible branches
  Bayes (window)        log window prior + SHG log-likelihood
  Bayes (flat)          flat prior + SHG log-likelihood (= SHG only within the window)

SHG modalities at N = 1e3 photons/setting. Writes results/shg_bayes.json and
figures/shg_bayes.png; does not modify earlier results.

    python scripts/shg_bayes.py           # ~2 min
"""
import os, sys, json, time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from moiremap import shg
from moiremap.simulate import field_from_J0, render, degrade
from moiremap.hetero import process_prior
from shg_fusion import INFO, sample_device, candidates, twist, strain_dev, plausible
from shg_identifiability import obs_region, class_score

MODES = [("intensity", "overlap", 0.0), ("cans", "overlap", 0.0),
         ("cans", "overlap", np.pi / 4), ("intensity", "separate", 0.0)]
N = 1e3


def log_window_prior(J):
    se, st = process_prior(INFO)
    return -0.5 * ((strain_dev(J) / se) ** 2 + (np.radians(twist(J)) / st) ** 2)


if __name__ == "__main__":
    t0 = time.time()
    rng = np.random.default_rng(11)
    n_dev = int(os.environ.get("BAYES_DEVICES", 600))
    rows = []
    for i in range(n_dev):
        J0 = sample_device(rng, 3.0)
        u, _ = field_from_J0(rng, J0, disorder_max_deg=0.05, registry_nm=INFO["a1_nm"])
        img = degrade(render(u, INFO["a1_nm"]), 0.5, rng)
        cands = [J for J in candidates(img) if plausible(J)] or candidates(img)
        tt = twist(J0)
        ok = lambda J: abs(twist(J) - tt) < 0.15
        lp = np.array([log_window_prior(J) for J in cands])
        row = {"true_twist_deg": float(tt), "n_plausible": len(cands),
               "moire_window": bool(ok(cands[int(np.argmax(lp))])),
               "moire_flat": float(np.mean([ok(J) for J in cands]))}   # expected accuracy of a random pick
        th1 = rng.uniform(0, 2 * np.pi)
        for kind, region, ph in MODES:
            r = np.exp(1j * ph)
            A = obs_region(kind, np.array([th1]), [(0, 1), (np.radians(tt), r)], region)[0]
            data = shg.measure(kind, A, N, rng)
            ll = np.array([class_score(kind, data, N, [[(0, 1), (np.radians(twist(J)), r)]], region)
                           for J in cands])
            key = f"{kind}|{region}|phase={ph:.2f}"
            row[f"shg_only|{key}"] = bool(ok(cands[int(np.argmax(ll))]))
            row[f"bayes_window|{key}"] = bool(ok(cands[int(np.argmax(ll + lp))]))
        rows.append(row)
        if (i + 1) % 100 == 0:
            print(f"{i+1}/{n_dev} [{time.time()-t0:.0f}s]", flush=True)

    bins = [(0, 1), (1, 2), (2, 3)]
    keys = [k for k in rows[0] if k not in ("true_twist_deg", "n_plausible")]
    summary = {}
    for lo, hi in bins:
        sel = [r for r in rows if lo <= abs(r["true_twist_deg"]) < hi]
        summary[f"{lo}-{hi} deg"] = {"n": len(sel), **{k: float(np.mean([r[k] for r in sel])) for k in keys}}
    json.dump({"pair": INFO["name"], "photons_per_setting": N, "n_devices": n_dev,
               "window_twist_max_deg": INFO["twist_max"], "summary": summary, "rows": rows,
               "note": "theoretical/synthetic; R stacking assumed; shot-noise-limited SHG"},
              open("results/shg_bayes.json", "w"), indent=1)
    for b, s in summary.items():
        print(b, {k: round(v, 3) for k, v in s.items()})

    # figure: per mode, window prior alone / SHG alone / Bayes, by twist bin
    fig, axs = plt.subplots(1, len(MODES), figsize=(17, 3.8), sharey=True)
    names = {"intensity|overlap|phase=0.00": "intensity, overlap",
             "cans|overlap|phase=0.00": "complex amp., overlap, Δφ=0",
             "cans|overlap|phase=0.79": "complex amp., overlap, Δφ=π/4",
             "intensity|separate|phase=0.00": "intensity, separate monolayers"}
    x = np.arange(len(bins)); w = 0.2
    for ax, (kind, region, ph) in zip(axs, MODES):
        key = f"{kind}|{region}|phase={ph:.2f}"
        S = [summary[f"{lo}-{hi} deg"] for lo, hi in bins]
        for k, (lab, f, c) in enumerate([("moiré, window prior", lambda s: s["moire_window"], "0.45"),
                                          ("moiré, flat prior", lambda s: s["moire_flat"], "0.75"),
                                          ("SHG only", lambda s: s[f"shg_only|{key}"], "#60a5fa"),
                                          ("Bayes: window prior × SHG", lambda s: s[f"bayes_window|{key}"], "#059669")]):
            ax.bar(x + (k - 1.5) * w, [f(s) for s in S], w, label=lab, color=c)
        ax.set_xticks(x); ax.set_xticklabels([f"{lo}–{hi}°" for lo, hi in bins])
        ax.set_title(names[key], fontsize=10); ax.set_ylim(0, 1.05)
    axs[0].set_ylabel("correct branch chosen")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.06))
    fig.suptitle(f"Combining the moiré prior with SHG (MoS2/WSe2, 10^3 photons/setting, n = {n_dev})", y=1.02)
    plt.tight_layout(); plt.savefig("figures/shg_bayes.png", dpi=150, bbox_inches="tight")
    print(f"done in {time.time()-t0:.0f}s")
