"""
Stage 6b: fuse moire imaging with SHG to pick the right point-group branch.

SUPERSEDED by scripts/shg_bayes.py: here the moire-only baseline chooses among all
branches while the SHG rule chooses among strain-plausible ones, which handicaps the
baseline. Kept for the record (results/shg_fusion.json).

THEORETICAL / SYNTHETIC. MoS2/WSe2 heterobilayers (literature lattice constants) are
simulated with twists up to 3 deg, beyond the near-aligned window where Stage 4 needed a
process-window prior. For each noisy moire image, GPA's global peaks are mapped to every
point-group branch (candidate J). Branch choice is compared for:
  prior : the Stage-4 rule (closest to expected strain and twist window), image only
  shg   : among strain-plausible branches, the one maximizing the SHG likelihood
          (absolute orientation as nuisance), for several SHG modalities / photon budgets.
Stacking is assumed R-type (near 0 deg) here; R vs H is analyzed separately in
shg_identifiability.py.

    python scripts/shg_fusion.py                     # ~5-10 min
"""
import os, sys, json, time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from moiremap import shg
from moiremap.simulate import field_from_J0, render, degrade, recip_vectors, FOV_NM, NU
from moiremap.gpa import _find_peaks
from moiremap.hetero import pair_info, moire_periods, process_prior
from shg_identifiability import obs_region, class_score

D2R = np.pi / 180
INFO = pair_info(("MoS2", "WSe2"))
G = recip_vectors(INFO["a1_nm"])
D = INFO["d_nom"]


def sample_device(rng, twist_max_deg):
    for _ in range(500):
        th = D2R * rng.uniform(0, twist_max_deg) * rng.choice([-1, 1])
        e_iso = rng.uniform(-0.3, 0.15) * D
        eps, phi = rng.uniform(0, 0.15 * D), rng.uniform(0, np.pi)
        R = np.array([[np.cos(phi), -np.sin(phi)], [np.sin(phi), np.cos(phi)]])
        J0 = (D + e_iso) * np.eye(2) + eps * R @ np.diag([1, -NU]) @ R.T + th * np.array([[0, -1], [1, 0]])
        L = moire_periods(J0, INFO["a1_nm"])
        if L.min() >= 5.5 and L.max() <= 35:
            return J0
    raise RuntimeError


def candidates(img):
    """All point-group branches consistent with the image's two strongest moire peaks."""
    to = 2 * np.pi / FOV_NM
    p1, p2 = _find_peaks(img)
    K = np.stack([p1 * to, p2 * to], 1)
    gs = list(G) + list(-G)
    out = []
    for a in range(6):
        for b in range(6):
            Gm = np.stack([gs[a], gs[b]], 1)
            if abs(np.linalg.det(Gm)) < 1e-6:
                continue
            J = (K @ np.linalg.inv(Gm)).T
            if not any(np.allclose(J, c, atol=1e-6) for c in out):
                out.append(J)
    return out


twist = lambda J: np.degrees((J[1, 0] - J[0, 1]) / 2)
strain_dev = lambda J: np.linalg.norm((J + J.T) / 2 - D * np.eye(2))


def prior_choice(cands):
    se, st = process_prior(INFO)
    return min(cands, key=lambda J: (strain_dev(J) / se) ** 2 + (np.radians(twist(J)) / st) ** 2)


# strain plausibility = the sampled process window (isotropic up to 0.3 d, anisotropic
# up to 0.15 d). v1 used a fixed 1.2 % cutoff, which excluded ~9 % of true states
# (kept as results/shg_fusion_v1_cutoff_bug.json).
STRAIN_MAX = np.sqrt(2) * 0.3 * D + 0.15 * D * np.sqrt(1 + NU ** 2) + 1e-4


def plausible(J):
    return strain_dev(J) <= STRAIN_MAX and abs(twist(J)) <= 5


def shg_choice(cands, data, kind, region, N, r):
    plaus = [J for J in cands if plausible(J)]
    if not plaus:
        plaus = cands
    scores = [class_score(kind, data, N, [[(0, 1), (np.radians(twist(J)), r)]], region) for J in plaus]
    return plaus[int(np.argmax(scores))]


MODES = [("intensity", "overlap", np.exp(0j)), ("cans", "overlap", np.exp(0j)),
         ("cans", "overlap", np.exp(1j * np.pi / 4)), ("intensity", "separate", np.exp(0j))]
NS = [1e2, 1e3, 1e4, 1e5]

if __name__ == "__main__":
    t0 = time.time()
    rng = np.random.default_rng(7)
    n_dev = int(os.environ.get("FUSION_DEVICES", 150))
    rows = []
    for i in range(n_dev):
        J0 = sample_device(rng, 3.0)
        u, J = field_from_J0(rng, J0, disorder_max_deg=0.05, registry_nm=INFO["a1_nm"])
        img = degrade(render(u, INFO["a1_nm"]), 0.5, rng)
        cands = candidates(img)
        true_tw = twist(J0)
        ok = lambda Jc: abs(twist(Jc) - true_tw) < 0.15
        n_plaus = sum(plausible(c) for c in cands)
        row = {"true_twist_deg": float(true_tw), "moire_rotation_deg": float(np.degrees(np.arctan2(
               abs(np.radians(true_tw)), D + (J0[0, 0] + J0[1, 1]) / 2 - D))),
               "n_candidates": len(cands), "n_plausible": int(n_plaus),
               "correct_branch_present": bool(any(ok(c) for c in cands)),
               "prior_correct": bool(ok(prior_choice(cands)))}
        th1 = rng.uniform(0, 2 * np.pi)
        for kind, region, r in MODES:
            for N in NS:
                A = obs_region(kind, np.array([th1]), [(0, 1), (np.radians(true_tw), r)], region)[0]
                data = shg.measure(kind, A, N, rng)
                key = f"{kind}|{region}|phase={np.angle(r):.2f}|N={int(N)}"
                row[key] = bool(ok(shg_choice(cands, data, kind, region, N, r)))
        rows.append(row)
        if (i + 1) % 25 == 0:
            print(f"{i+1}/{n_dev} devices [{time.time()-t0:.0f}s]", flush=True)

    # summarize by twist bin
    bins = [(0, 1), (1, 2), (2, 3)]
    keys = [k for k in rows[0] if "|" in k]
    summary = {}
    for lo, hi in bins:
        sel = [r for r in rows if lo <= abs(r["true_twist_deg"]) < hi]
        s = {"n": len(sel),
             "correct_branch_present": float(np.mean([r["correct_branch_present"] for r in sel])),
             "moire_only_prior": float(np.mean([r["prior_correct"] for r in sel]))}
        for k in keys:
            s[k] = float(np.mean([r[k] for r in sel]))
        summary[f"{lo}-{hi} deg"] = s
    json.dump({"pair": INFO["name"], "n_devices": n_dev, "noise": 0.5,
               "window_twist_max_deg": INFO["twist_max"], "summary": summary, "rows": rows,
               "note": "theoretical/synthetic; R stacking assumed; shot-noise-limited SHG"},
              open("results/shg_fusion.json", "w"), indent=1)
    print(json.dumps(summary, indent=1))
    print(f"done in {time.time()-t0:.0f}s")
