"""
Second-harmonic generation (SHG) forward model for twisted / stacked hexagonal bilayers.

Purpose: decide which crystallographic ambiguities of moire imaging can be resolved by
nonlinear optics. THEORETICAL MODEL ONLY: no experimental SHG data are used.

Physics (normal incidence, in-plane fields):
- Each noncentrosymmetric monolayer (D3h: TMD, hBN) radiates a dipole SHG field
      P_crystal = a * (Ex'^2 - Ey'^2, -2 Ex' Ey')
  in its crystal frame (x' = armchair direction), with a complex amplitude a. Rotating
  the crystal by theta gives a parallel-channel amplitude a*cos3(phi - theta), i.e. the
  familiar cos^2(3 theta) intensity law, and circular components carrying exp(+-3i theta)
  (the geometric phase quoted in arXiv:2601.08830). These are checked numerically in
  scripts/shg_identifiability.py, not assumed.
- A bilayer's dipole SHG is the coherent sum of its layers. The ratio r = a2/a1 holds
  the material difference and any interlayer propagation phase.
- Optional quadrupole floor for (near-)centrosymmetric stacks: an extra C3 term
  q * (crystal-frame dipole form at angle theta_q). Only its reported relative strength
  (~1e-4 for bilayer 2H-TMD, ~1e-5 for bilayer hBN, in intensity) and its 120-degree
  periodicity come from arXiv:2601.08830; its true tensor form is in that paper's SI,
  which was not available, so this term is a stand-in.

Detection models (shot-noise limited, ideal):
- "intensity": polarization-resolved counts, Poisson(N |A|^2), parallel + perpendicular.
- "circular": counts for circular input / circular output, Poisson(N |A|^2) (SHG-CD).
- "cans": complex-amplitude homodyne with a phase-locked reference (as in the 2026
  paper's interferometer): sqrt(N) A + complex Gaussian noise, variance 1/4 per quadrature.
N = expected photons per setting from a unit-amplitude monolayer at its maximum.
"""
import numpy as np

PHI = np.radians(np.arange(0, 180, 10))     # input polarization angles (18 settings)


def rot(t):
    c, s = np.cos(t), np.sin(t)
    return np.array([[c, -s], [s, c]])


def layer_P(E, theta, a):
    """SHG polarization (lab frame, complex 2-vector) of one D3h layer at armchair angle theta."""
    Ec = rot(-theta) @ E
    Pc = a * np.array([Ec[0] ** 2 - Ec[1] ** 2, -2 * Ec[0] * Ec[1]])
    return rot(theta) @ Pc


def stack_P(E, thetas, amps, quad=None):
    P = sum(layer_P(E, t, a) for t, a in zip(thetas, amps))
    if quad is not None:                      # (q, theta_q): stand-in quadrupole floor
        P = P + layer_P(E, quad[1], quad[0])
    return P


def linear_amplitudes(thetas, amps, quad=None, phis=PHI):
    """Complex parallel and perpendicular amplitudes for linear input at each angle phi."""
    out = []
    for p in phis:
        e = np.array([np.cos(p), np.sin(p)]); eperp = np.array([-np.sin(p), np.cos(p)])
        P = stack_P(e.astype(complex), thetas, amps, quad)
        out.append([P @ e, P @ eperp])
    return np.array(out)                      # (n_phi, 2) complex


def circular_amplitudes(thetas, amps, quad=None):
    """Amplitudes for circular input sigma_in = +-1 projected on circular outputs."""
    out = []
    for si in (+1, -1):
        Ein = np.array([1, 1j * si]) / np.sqrt(2)
        P = stack_P(Ein, thetas, amps, quad)
        out.append([P @ (np.array([1, 1j * so]) / np.sqrt(2)).conj() for so in (+1, -1)])
    return np.array(out)                      # (2 in, 2 out) complex


def observables(kind, thetas, amps, quad=None):
    if kind in ("intensity", "cans"):
        return linear_amplitudes(thetas, amps, quad).ravel()
    if kind == "circular":
        return circular_amplitudes(thetas, amps, quad).ravel()
    raise ValueError(kind)


def measure(kind, A, N, rng):
    """Simulated shot-noise-limited data for noiseless amplitudes A (complex array)."""
    if kind in ("intensity", "circular"):
        return rng.poisson(N * np.abs(A) ** 2).astype(float)
    noise = (rng.standard_normal(A.shape) + 1j * rng.standard_normal(A.shape)) * 0.5
    return np.sqrt(N) * A + noise


def loglik(kind, data, A, N):
    """Log-likelihood of data given model amplitudes A (up to constants)."""
    if kind in ("intensity", "circular"):
        lam = N * np.abs(A) ** 2 + 1e-9       # tiny floor: zero-mean channels
        return float(np.sum(data * np.log(lam) - lam))
    r = data - np.sqrt(N) * A
    return float(-2.0 * np.sum(np.abs(r) ** 2))   # variance 1/4 per quadrature
