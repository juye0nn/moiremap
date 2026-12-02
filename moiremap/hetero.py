"""
Heterobilayer moire images built from real lattice constants, with
process-induced strain as the quantity to recover.

Relative displacement gradient of layer 2 w.r.t. layer 1 (layer 1 = the one
with the smaller lattice constant a1):

    J = d_nom * I          built-in lattice mismatch (known from the materials data)
      + e_iso * I          process strain: growth / transfer / ALD capping (isotropic part)
      + E_aniso            process heterostrain (anisotropic part)
      + theta * [[0,-1],[1,0]]   twist
      + disorder           smooth twist and strain puddles

d_nom = 1 - a1/a2 is the moire-equivalent mismatch (moire wavevector = J^T g1).

Targets per pixel: signed twist (deg) and the PROCESS strain
    e_proc = sym(J) - d_nom * I     (exx, eyy, exy in %)
i.e. what processing did to the bilayer beyond its natural mismatch.

Because d_nom > 0 is known, J and -J are distinguishable, so (unlike a
homobilayer) the twist SIGN is measurable.
"""
import numpy as np
from .simulate import field_from_J0, render, degrade, NU, N_PIX, FOV_NM
from .materials import pair, PAIRS, MIN_TWIST, LATTICE

H_NAMES = ["twist (deg)", "process e_xx (%)", "process e_yy (%)", "process e_xy (%)"]
H_MEAN = np.array([0.0, -0.2, -0.2, 0.0], np.float32)
H_STD = np.array([1.2, 0.5, 0.5, 0.2], np.float32)
PSI_MAX = 25.0                # max moire rotation (deg) for mismatch-dominated pairs
L_MIN, L_MAX = 5.5, 35.0      # moire periods (nm) resolvable in a 128 px / 120 nm image


def pair_info(p):
    """Per-pair sampling ranges.

    Mismatch-dominated pairs are studied near alignment: twist up to d/2 rad,
    which keeps the moire rotation (magnified ~theta/d) under ~27 deg. Beyond
    ~30 deg the hexagonal moire's 60-deg symmetry makes a different
    (twist, strain) pair produce the same image. Twist-dominated pairs
    (near-matched lattices) use 1-2 deg, like a homobilayer.
    """
    n1, a1, n2, a2, d = pair(*p)
    mn = MIN_TWIST.get(tuple(p), MIN_TWIST.get(tuple(p[::-1]), 0.0))
    tmax = 2.0 if mn > 0 else min(2.0, float(np.degrees(np.tan(np.radians(25)) * d)))
    return {"name": f"{n1}/{n2}", "a1_nm": a1 / 10, "a2_nm": a2 / 10, "d_nom": d,
            "min_twist": mn, "twist_max": tmax, "aniso_max": min(0.003, 0.15 * d) if mn == 0 else 0.003}


def info_from_constants(name, a1_A, a2_A, min_twist=0.0):
    """Pair dict for any two hexagonal lattices (a1 < a2, in Angstrom)."""
    d = 1 - a1_A / a2_A
    tmax = 2.0 if min_twist > 0 else min(2.0, float(np.degrees(np.tan(np.radians(25)) * d)))
    return {"name": name, "a1_nm": a1_A / 10, "a2_nm": a2_A / 10, "d_nom": d,
            "min_twist": min_twist, "twist_max": tmax,
            "aniso_max": min(0.003, 0.15 * d) if min_twist == 0 else 0.003}


def process_prior(info):
    """Expected process window: (strain scale, twist scale in rad)."""
    return (max(0.3 * info["d_nom"], info["aniso_max"]), np.radians(info["twist_max"]))


def moire_periods(J0, a1_nm):
    G = 4 * np.pi / (np.sqrt(3) * a1_nm) * np.stack(
        [np.cos(np.radians([90, 210, 330])), np.sin(np.radians([90, 210, 330]))], 1)
    k = np.linalg.norm(G @ J0, axis=1)          # |J^T g| for each g
    return 4 * np.pi / (np.sqrt(3) * k)


def sample_J0(rng, info, iso_frac=(-0.3, 0.15)):
    """Mean gradient for one device; resampled until the moire is resolvable."""
    d = info["d_nom"]
    aniso_max = info["aniso_max"]
    for _ in range(200):
        mag = rng.uniform(info["min_twist"], info["twist_max"])
        th = np.radians(mag * rng.choice([-1, 1]))
        e_iso = rng.uniform(*iso_frac) * d
        eps, phi = rng.uniform(0, aniso_max), rng.uniform(0, np.pi)
        R = np.array([[np.cos(phi), -np.sin(phi)], [np.sin(phi), np.cos(phi)]])
        E = eps * R @ np.diag([1, -NU]) @ R.T
        J0 = (d + e_iso) * np.eye(2) + E + th * np.array([[0, -1], [1, 0]])
        L = moire_periods(J0, info["a1_nm"])
        # moire rotation relative to the atomic lattice: |psi| ~ atan(theta / d_eff)
        psi = np.degrees(np.arctan2(abs(th), d + e_iso))
        if info["min_twist"] == 0 and psi > PSI_MAX:
            continue
        if L.min() >= L_MIN and L.max() <= L_MAX:
            return J0
    raise RuntimeError("no resolvable configuration for " + info["name"])


def maps(J, d_nom):
    tw = np.degrees((J[1, 0] - J[0, 1]) / 2)
    return np.stack([tw, 100 * (J[0, 0] - d_nom), 100 * (J[1, 1] - d_nom),
                     50 * (J[0, 1] + J[1, 0])]).astype(np.float32)


def make_example(rng, info, noise=None, J0=None, **kw):
    J0 = sample_J0(rng, info, **kw) if J0 is None else J0
    u, J = field_from_J0(rng, J0, registry_nm=info["a1_nm"])
    noise = rng.uniform(0, 1.2) if noise is None else noise
    return degrade(render(u, info["a1_nm"]), noise, rng), maps(J, info["d_nom"])


def make_dataset(n, seed, pairs=PAIRS, noise=None):
    rng = np.random.default_rng(seed)
    infos = [pair_info(p) for p in pairs]
    X = np.zeros((n, 1, N_PIX, N_PIX), np.float32)
    Y = np.zeros((n, 4, N_PIX, N_PIX), np.float32)
    P = np.zeros(n, np.int64)
    for i in range(n):
        P[i] = rng.integers(len(infos))
        X[i, 0], Y[i] = make_example(rng, infos[P[i]], noise)
    return X, Y, P, infos


def hybrid_channels(X, P, infos, sigma_k=2.0):
    """Network input: image, normalized GPA maps (4), and the known mismatch."""
    from .gpa import gpa_hetero
    out = np.zeros((len(X), 6) + X.shape[-2:], np.float32)
    for i in range(len(X)):
        inf = infos[P[i]]
        out[i, 0] = X[i, 0]
        g = (gpa_hetero(X[i, 0], inf, sigma_k) - H_MEAN[:, None, None]) / H_STD[:, None, None]
        out[i, 1:5] = np.clip(np.nan_to_num(g), -6, 6)
        out[i, 5] = inf["d_nom"] / 0.04
    return out
