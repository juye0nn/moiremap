"""
Stage 6: which crystallographic ambiguities of moire imaging can nonlinear optics resolve?

THEORETICAL / SYNTHETIC ANALYSIS. No experimental SHG data are used (none were found
with an availability statement for arXiv:2601.08830 or Nature 632, 1038 (2024)).

Moire-scale images give the relative deformation J of two lattices only up to the
hexagonal point group. Three ambiguities follow:
  A  R vs H stacking: relative rotation D vs D + 60 deg gives the same moire.
  B  twist sign in homobilayers (J vs -J).
  C  point-group branches: e.g. MoS2/WSe2 (+0.67 deg, +0.61%) vs (-1.72 deg, -0.45%)
     give the same image (found in Stage 4 of HISTORY.md).
For each, we ask whether polarization-resolved SHG intensity, circular SHG (SHG-CD) or
complex-amplitude homodyne SHG ("cans") can tell the hypotheses apart, measured on the
overlap region alone or on each layer's exposed monolayer region, and how many photons
it takes (generalized likelihood ratio test, nuisance = unknown absolute orientation).

    python scripts/shg_identifiability.py            # ~10-20 min on 2 CPU cores
"""
import os, sys, json, time
import numpy as np
from scipy.optimize import minimize_scalar
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from moiremap import shg

D2R = np.pi / 180
PHI = shg.PHI


# ---------------------------------------------------------------- fast closed forms
def obs_fast(kind, th1, layers):
    """Noiseless observables for a vector of absolute orientations th1 (rad).

    layers: list of (offset_rad, complex amplitude); layer angle = th1 + offset.
    Returns (len(th1), n_obs) complex.
    """
    th1 = np.atleast_1d(th1)[:, None]
    if kind in ("intensity", "cans"):
        par = sum(a * np.cos(3 * (PHI[None, :] - th1 - o)) for o, a in layers)
        per = sum(-a * np.sin(3 * (PHI[None, :] - th1 - o)) for o, a in layers)
        return np.stack([par, per], -1).reshape(len(th1), -1)
    cp = np.sqrt(2) * sum(a * np.exp(3j * (th1[:, 0] + o)) for o, a in layers)
    cm = np.sqrt(2) * sum(a * np.exp(-3j * (th1[:, 0] + o)) for o, a in layers)
    return np.stack([cp, cm], -1)


def obs_region(kind, th1, layers, region):
    """'overlap': the stack; 'separate': each layer measured alone (exposed monolayers)."""
    if region == "overlap":
        return obs_fast(kind, th1, layers)
    return np.concatenate([obs_fast(kind, th1, [l]) for l in layers], -1)


def ll_vec(kind, data, A, N):
    if kind in ("intensity", "circular"):
        lam = N * np.abs(A) ** 2 + 1e-9
        return np.sum(data * np.log(lam) - lam, -1)
    return -2.0 * np.sum(np.abs(data[None, :] - np.sqrt(N) * A) ** 2, -1)


GRID = np.arange(0, 360, 0.25) * D2R


def class_score(kind, data, N, members, region):
    """max over class members and absolute orientation (grid, then local refinement)."""
    best = -np.inf
    for layers in members:
        ll = ll_vec(kind, data, obs_region(kind, GRID, layers, region), N)
        t0 = GRID[np.argmax(ll)]
        f = lambda t: -ll_vec(kind, data, obs_region(kind, np.array([t]), layers, region), N)[0]
        r = minimize_scalar(f, bounds=(t0 - 0.5 * D2R, t0 + 0.5 * D2R), method="bounded",
                            options={"xatol": 1e-7})
        best = max(best, -r.fun, ll.max())
    return best


def accuracy(kind, region, classes, N, trials, rng):
    """Fraction of trials where the true class wins the GLRT (random true member and angle)."""
    ok = 0
    for _ in range(trials):
        c = rng.integers(len(classes))
        members = classes[c]
        layers = members[rng.integers(len(members))]
        th = rng.uniform(0, 2 * np.pi)
        A = obs_region(kind, np.array([th]), layers, region)[0]
        data = shg.measure(kind, A, N, rng)
        scores = [class_score(kind, data, N, m, region) for m in classes]
        ok += int(np.argmax(scores) == c)
    return ok / trials


def gap(kind, region, classes):
    """Noiseless distinguishability: min over true angle (sampled) of the min distance
    between the true observables and any observable of the other class (any angle).
    For intensities the distance uses |A|^2 (what is measured). 0 => not identifiable."""
    worst = np.inf
    rng = np.random.default_rng(0)
    for c, members in enumerate(classes):
        for layers in members:
            for th in rng.uniform(0, 2 * np.pi, 24):
                A = obs_region(kind, np.array([th]), layers, region)[0]
                for c2, m2 in enumerate(classes):
                    if c2 == c:
                        continue
                    for l2 in m2:
                        B = obs_region(kind, GRID, l2, region)
                        if kind in ("intensity", "circular"):
                            d = np.linalg.norm(np.abs(B) ** 2 - np.abs(A) ** 2, axis=1)
                        else:
                            d = np.linalg.norm(B - A, axis=1)
                        t0 = GRID[np.argmin(d)]
                        def f(t):
                            Bt = obs_region(kind, np.array([t]), l2, region)[0]
                            return (np.linalg.norm(np.abs(Bt) ** 2 - np.abs(A) ** 2)
                                    if kind != "cans" else np.linalg.norm(Bt - A))
                        r = minimize_scalar(f, bounds=(t0 - 0.5 * D2R, t0 + 0.5 * D2R),
                                            method="bounded", options={"xatol": 1e-9})
                        worst = min(worst, r.fun)
    return float(worst)


# ---------------------------------------------------------------- checks
def symmetry_checks():
    out = {}
    rng = np.random.default_rng(1)
    # 1. closed forms equal the full tensor model (random stacks, complex amplitudes)
    err = 0
    for _ in range(20):
        ths = rng.uniform(0, 2 * np.pi, 2); am = rng.normal(size=2) + 1j * rng.normal(size=2)
        layers = [(ths[0] - ths[0], am[0]), (ths[1] - ths[0], am[1])]
        full_lin = shg.linear_amplitudes(ths, am).ravel()
        fast_lin = obs_fast("cans", np.array([ths[0]]), layers)[0]
        full_c = shg.circular_amplitudes(ths, am)
        fast_c = obs_fast("circular", np.array([ths[0]]), layers)[0]
        err = max(err, np.abs(full_lin - fast_lin).max(),
                  np.abs(full_c[0, 1] - fast_c[0]), np.abs(full_c[1, 0] - fast_c[1]),
                  np.abs(full_c[0, 0]), np.abs(full_c[1, 1]))
    out["closed_forms_match_tensor_model_max_abs_err"] = float(err)
    # 2. monolayer: intensity is 60-deg periodic in orientation, complex amplitude 120-deg
    th = 0.37
    I = lambda t: np.abs(shg.linear_amplitudes([t], [1.0])) ** 2
    A = lambda t: shg.linear_amplitudes([t], [1.0])
    out["monolayer_intensity_60deg_periodic"] = bool(np.allclose(I(th), I(th + np.pi / 3)))
    out["monolayer_amplitude_flips_sign_at_60deg"] = bool(np.allclose(A(th), -A(th + np.pi / 3)))
    out["monolayer_amplitude_120deg_periodic"] = bool(np.allclose(A(th), A(th + 2 * np.pi / 3)))
    out["monolayer_parallel_intensity_is_cos2_3phi"] = bool(np.allclose(
        I(th)[:, 0], np.cos(3 * (PHI - th)) ** 2))
    # 3. circular phase winds as exp(+-3i theta)
    c1 = shg.circular_amplitudes([0.2], [1.0]); c2 = shg.circular_amplitudes([0.3], [1.0])
    out["circular_phase_slope_plus"] = float(np.angle(c2[0, 1] / c1[0, 1]) / 0.1)
    out["circular_phase_slope_minus"] = float(np.angle(c2[1, 0] / c1[1, 0]) / 0.1)
    # 4. moire-scale image is identical for relative rotation D and D + 60 deg
    #    (same Bravais lattice => same displacement gradient => same image)
    from moiremap.simulate import field_from_J0, render
    th_t = np.radians(1.1)
    R = lambda t: np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    g = 4 * np.pi / (np.sqrt(3) * 0.316) * np.stack(
        [np.cos(np.radians([90, 210, 330])), np.sin(np.radians([90, 210, 330]))], 1)
    k1 = sorted([tuple(np.round(gi - R(th_t) @ gi, 9)) for gi in np.vstack([g, -g])])
    k2 = sorted([tuple(np.round(gi - R(th_t + np.pi / 3) @ gi2, 9))
                 for gi in np.vstack([g, -g]) for gi2 in np.vstack([g, -g])
                 if np.allclose(R(np.pi / 3) @ gi2, gi) or False])
    # moire wavevectors are differences g - R g' over matched pairs; rotating layer 2 by
    # 60 deg permutes its reciprocal vectors, leaving the set {g - R(D) g} unchanged:
    set_D = {tuple(np.round(gi - R(th_t) @ gi, 9)) for gi in np.vstack([g, -g])}
    gperm = np.vstack([g, -g]) @ R(-np.pi / 3).T                      # same set, relabeled
    set_D60 = {tuple(np.round(gi - R(th_t + np.pi / 3) @ gp, 9))
               for gi, gp in zip(np.vstack([g, -g]), gperm)}
    out["moire_wavevectors_identical_for_D_and_D_plus_60"] = set_D == set_D60
    return out


# ---------------------------------------------------------------- tasks
def tasks():
    d = D2R
    T = []
    # A: R vs H stacking, homobilayer (e.g. MoS2/MoS2 or hBN), twist 1.1 deg, sign unknown
    for beta in [0.0, 0.5]:
        a2 = np.exp(1j * beta)
        T.append({"task": "A_R_vs_H", "label": f"homobilayer, interlayer phase {beta:g} rad",
                  "classes": [[[(0, 1), (+1.1 * d, a2)], [(0, 1), (-1.1 * d, a2)]],
                              [[(0, 1), (61.1 * d, a2)], [(0, 1), (58.9 * d, a2)]]]})
    # B: twist sign, homobilayer, vs interlayer phase (contact ~0; MEMS gap large)
    for beta in [0.0, 0.05, 0.5, np.pi / 2]:
        a2 = np.exp(1j * beta)
        T.append({"task": "B_twist_sign", "label": f"homobilayer, interlayer phase {beta:.2f} rad",
                  "classes": [[[(0, 1), (+1.1 * d, a2)]], [[(0, 1), (-1.1 * d, a2)]]]})
    # C: Stage-4 point-group branches, MoS2/WSe2; R/H unknown within each branch
    for alpha in [0.0, np.pi / 4, np.pi / 2]:
        r = np.exp(1j * alpha)
        T.append({"task": "C_branch_MoS2_WSe2", "label": f"|r|=1, phase difference {alpha:.2f} rad",
                  "classes": [[[(0, 1), (0.67 * d, r)], [(0, 1), (60.67 * d, r)]],
                              [[(0, 1), (-1.72 * d, r)], [(0, 1), (58.28 * d, r)]]]})
    return T


if __name__ == "__main__":
    t0 = time.time()
    os.makedirs("results", exist_ok=True); os.makedirs("figures", exist_ok=True)
    checks = symmetry_checks()
    print(json.dumps(checks, indent=1))
    assert checks["closed_forms_match_tensor_model_max_abs_err"] < 1e-12
    assert checks["monolayer_intensity_60deg_periodic"] and checks["monolayer_amplitude_flips_sign_at_60deg"]
    assert checks["moire_wavevectors_identical_for_D_and_D_plus_60"]

    Ns = [10 ** k for k in range(1, 9)]
    TRIALS = int(os.environ.get("SHG_TRIALS", 120))
    rng = np.random.default_rng(2026)
    rows = []
    for t in tasks():
        for region in ["overlap", "separate"]:
            for kind in ["intensity", "circular", "cans"]:
                g = gap(kind, region, t["classes"])
                accs = [accuracy(kind, region, t["classes"], N, TRIALS, rng) for N in Ns]
                Nstar = next((N for N, a in zip(Ns, accs) if a >= 0.95), None)
                rows.append({"task": t["task"], "case": t["label"], "region": region,
                             "modality": kind, "noiseless_gap": g, "accuracy": accs,
                             "photons_for_95pct": Nstar})
                print(f"{t['task']:20s} {t['label']:40s} {region:8s} {kind:9s} gap {g:.2e} "
                      f"acc {['%.2f' % a for a in accs]} N95 {Nstar}  [{time.time()-t0:.0f}s]",
                      flush=True)

    # near-2H crossover (analytic): dipole |1 - exp(3i d)| = 2|sin(3d/2)| vs quadrupole sqrt(eps)
    cross = {}
    for name, eps in [("bilayer 2H-TMD (QSHG ~1e-4 of monolayer)", 1e-4),
                      ("bilayer hBN (QSHG ~1e-5 of monolayer)", 1e-5)]:
        cross[name] = round(float(np.degrees((2 / 3) * np.arcsin(np.sqrt(eps) / 2))), 3)
    print("twist from 2H below which the quadrupole channel dominates (deg):", cross)

    json.dump({"checks": checks, "photon_grid": Ns, "trials": TRIALS, "rows": rows,
               "near_2H_crossover_deg": cross,
               "note": "theoretical/synthetic; shot-noise-limited ideal detection"},
              open("results/shg_identifiability.json", "w"), indent=1, default=float)
    print(f"done in {time.time()-t0:.0f}s")
