"""
Real materials data for process-relevant 2D layers.

Every number here comes from a published source (listed per entry). We use
one consistent literature set for the TMD and graphene lattice constants (all
from the same reference table), plus h-BN, plus *measured* lattice constants
from an MOCVD-grown WS2/WSe2 heterojunction that show process-induced strain.

Lattice constants are in Angstrom (in-plane a of the hexagonal monolayer).
"""

# --- relaxed monolayer lattice constants ------------------------------------
# MoS2, MoSe2, WS2, WSe2: arXiv:2205.01250 (TMDC/graphene heterostructure
# study; values taken from its refs [32, 63]).
# graphene 2.462 A and h-BN 2.504 A: arXiv:2501.16567 (and its refs). Small
# mismatches need precise values: rounded 2.47/2.50 would give a 20.6 nm
# graphene/hBN moire instead of the measured ~14 nm (arXiv:1805.10184,
# arXiv:1603.04765). See check_against_experiment().
LATTICE = {
    "graphene": {"a": 2.462, "src": "arXiv:2501.16567"},
    "hBN":      {"a": 2.504, "src": "arXiv:2501.16567"},
    "MoS2":     {"a": 3.166, "src": "arXiv:2205.01250"},
    "WS2":      {"a": 3.153, "src": "arXiv:2205.01250"},
    "MoSe2":    {"a": 3.288, "src": "arXiv:2205.01250"},
    "WSe2":     {"a": 3.282, "src": "arXiv:2205.01250"},
}

# --- process data -------------------------------------------------------------
# Measured in MOCVD-grown, laterally stitched WS2/WSe2 heterojunctions by
# sub-picometre STEM strain mapping (arXiv:1801.08053): WS2 3.182 +- 0.0005 A,
# WSe2 3.282 +- 0.001 A, i.e. 3.1 % mismatch vs 4.5 % for fully relaxed films
# (the paper's reference value). The difference is strain left by growth.
MOCVD_WS2_WSE2 = {"WS2": 3.182, "WSe2": 3.282, "mismatch_measured_pct": 3.1,
                  "mismatch_relaxed_pct_paper": 4.5, "src": "arXiv:1801.08053"}

# Reported synthesis / processing routes (with the source that reports them).
PROCESS_ROUTES = {
    "MoS2": {"routes": ["CVD", "MOCVD", "ALD", "sulfurization"],
             "src": "Nanoscale Adv. 3, 2117 (2021), review of wafer-scale MoS2 (PMC9419721)"},
    "WS2":  {"routes": ["CVD", "ALD (WO3 ALD + H2S conversion)"],
             "src": "par.nsf.gov/servlets/purl/10474721; arXiv:2509.12940"},
    "WSe2": {"routes": ["MOCVD"], "src": "arXiv:1801.08053"},
}

# ALD high-k dielectrics on MoS2 strain the layer. Reported qualitatively:
# tensile strain increase after Al2O3/HfO2 ALD (arXiv:2305.07933); PL red
# shift attributed to strain from ALD HfO2 (arXiv:1211.4136). We do not use a
# magnitude from these papers; we report moire sensitivity per 0.1 % instead.
ALD_STRAIN_NOTES = ["arXiv:2305.07933", "arXiv:1211.4136"]


def pair(top, bottom):
    """Order a pair so layer 1 has the smaller lattice constant.

    Returns (name1, a1, name2, a2, delta_eff) where delta_eff = 1 - a1/a2 is the
    moire-equivalent relative dilation (moire wavevector = delta_eff * g1).
    """
    (n1, a1), (n2, a2) = sorted([(top, LATTICE[top]["a"]), (bottom, LATTICE[bottom]["a"])],
                                key=lambda t: t[1])
    return n1, a1, n2, a2, 1 - a1 / a2


def moire_period(a1, a2, theta_deg):
    """Exact moire period (same units as a) for lattices a1 < a2 twisted by theta.

    lambda = a2 / sqrt(1 + r^2 - 2 r cos(theta)),  r = a2 / a1 ... written in the
    standard form  a1 (1+d) / sqrt(2 (1+d)(1-cos t) + d^2),  d = a2/a1 - 1.
    """
    import numpy as np
    d = a2 / a1 - 1
    t = np.radians(theta_deg)
    return a1 * (1 + d) / np.sqrt(2 * (1 + d) * (1 - np.cos(t)) + d ** 2)


def check_against_experiment():
    """Aligned graphene/hBN moire period should be ~14 nm (measured)."""
    L = moire_period(LATTICE["graphene"]["a"], LATTICE["hBN"]["a"], 0.0) / 10
    assert 13.0 < L < 15.5, L
    return L


# Pairs studied: process-relevant, first-order moire resolvable at the moire scale.
# Near-matched pairs (MoS2/WS2, 0.4 %) are used only at twist >= MIN_TWIST,
# where twist dominates the period and lattice-constant rounding matters less.
PAIRS = [("graphene", "hBN"), ("MoS2", "WSe2"), ("WS2", "WSe2"),
         ("MoS2", "MoSe2"), ("WS2", "MoSe2"), ("MoS2", "WS2")]
MIN_TWIST = {("MoS2", "WS2"): 1.0}
