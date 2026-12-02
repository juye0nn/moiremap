# What moiré imaging cannot determine, and which second-harmonic measurement can

*Stage 6 of moiremap. **Theoretical analysis with synthetic data.** No experimental
images or SHG measurements were analyzed.*

## Summary

Moiré-scale images (STM, dark-field TEM, our simulated ones) measure only the
**relative deformation** J of two hexagonal lattices, and only **up to the lattice's point
group**. Three crystallographic ambiguities follow:

| Ambiguity | Why moiré imaging can't resolve it |
|---|---|
| **A. R vs H stacking** (relative rotation Δ vs Δ + 60°) | Rotating a hexagonal Bravais lattice by 60° leaves it unchanged, so the moiré wavevectors are identical (checked numerically). |
| **B. Twist sign in homobilayers** | J and −J give the same moiré contrast. |
| **C. Point-group branches** | Different (twist, strain) pairs map to the same moiré peaks. Example from Stage 4: MoS₂/WSe₂ (+0.67°, +0.61%) and (−1.72°, −0.45%). |

Second-harmonic generation (SHG) probes the noncentrosymmetric *atomic* basis, not just
the Bravais lattice, so it can in principle see what the moiré cannot. Using a forward
model built from the D3h nonlinear tensor and a shot-noise-limited likelihood-ratio test,
we determine **which SHG modality resolves which ambiguity, and with how many photons**.
We then **fuse SHG with the moiremap pipeline** on simulated MoS₂/WSe₂ images.

**Main result.** Outside the near-aligned window (twist 1–3°), moiré imaging picks the
correct branch **36%** of the time with Stage 4's process-window prior, or **57%** with a
flat prior over the plausible window. Adding a simulated SHG measurement raises this to
**100%** at 10³ photons per setting (n = 378 simulated devices). Every rule chooses among
the same strain-plausible branches. This needs one of two asymmetries:

1. **Exposed monolayer regions** of each layer, measured with ordinary polarization-resolved
   intensity; or
2. **complex-amplitude (homodyne) SHG** on the overlap region, provided the two layers'
   nonlinear responses differ in phase.

Without either, SHG on the overlap stays weak (58–65%). For homobilayers with no
interlayer phase, **no optical measurement on the overlap can determine the twist sign at all.**
Combining the prior and the SHG likelihood (Bayes) keeps 98–100% inside the window for
every modality.

> **Correction (Stage 6c).** An earlier version reported "16% → 97–100%". That moiré-only
> baseline chose among *all* branches, while the SHG rule chose only among strain-plausible
> ones. The baseline was therefore given less information. The fair comparison above gives
> both rules the same candidates (`scripts/shg_bayes.py`). The earlier result is kept as
> `results/shg_fusion.json`.

## Background from the two papers (what we used, and only that)

From Tang et al., *Forbidden second harmonics in centrosymmetric bilayer crystals*,
arXiv:2601.08830 (2026):
- Monolayer SHG intensity follows cos²3θ. Conventional SHG cannot tell armchair "+" from
  "−" directions (a 60° ambiguity).
- Their complex-amplitude nonlinear spectroscopy (homodyne detection against a reference,
  phase-locked Michelson interferometer) resolves AC+ vs AC− **by the sign** of the signal.
- Centrosymmetric bilayers (2H-TMD, hBN, Bernal graphene) still radiate SHG through a
  **quadrupole** channel controlled by C₂ rather than inversion symmetry. It shows a 120°
  pattern and is ~10⁻⁴ (2H-TMD) / ~10⁻⁵ (hBN) as strong as a monolayer in intensity.
  Monolayer graphene, which has C₂, shows none.
- Circularly polarized SHG carries a geometric phase e^{±3iθ}.

From Tang et al., *On-chip multi-degree-of-freedom control of two-dimensional
materials*, Nature 632, 1038 (2024) (open version arXiv:2311.12030):
- A MEMS twists hBN bilayers (±10–12°, 1/3° steps) and varies their separation h. The
  nonlinear "pseudospin" is periodic in h with period λ/2.
- SHG circular dichroism is **antisymmetric in twist, vanishes at zero twist, and depends
  strongly on h.**

The quadrupole tensor's exact form is in the 2026 paper's supplement, which was not
available. Everything below uses the **dipole** model; the quadrupole channel enters only
through its reported relative strength.

## Model

- **Layer response.** Each D3h layer at armchair angle θ radiates, in its crystal frame,
  P = a·(E′ₓ² − E′ᵧ², −2E′ₓE′ᵧ), with complex amplitude a. This gives:
  - parallel-channel amplitude a·cos3(φ − θ), perpendicular −a·sin3(φ − θ);
  - for circular input of handedness σ, a single output of opposite handedness with
    amplitude √2·a·e^{3iσθ}.
  These closed forms match the tensor code to 4×10⁻¹⁵. The cos²3θ law, the
  60°/120° periodicities and the ±3θ phase winding are all **checked numerically**, not assumed.
- **Bilayer.** A coherent sum of the layer amplitudes, with complex ratio r = a₂/a₁. Its
  phase β collects the interlayer propagation phase and any difference between the two
  materials' nonlinear phases.
- **Measurements** (18 input polarizations; N = photons per setting from a unit monolayer):
  - *intensity*: Poisson counts in the parallel and perpendicular channels;
  - *circular*: Poisson counts for circular input and output (SHG-CD);
  - *complex amplitude*: √N·A plus Gaussian noise of variance ¼ per quadrature (ideal
    shot-noise-limited homodyne with a phase-locked reference).
- **Decision.** A generalized likelihood-ratio test between the hypothesis classes, with the
  unknown absolute orientation as a nuisance parameter. "Photons for 95%" is the smallest
  N in {10¹ … 10⁸} giving ≥ 95% correct over 120 random trials. A case is "not
  identifiable" when the noiseless distance between classes is zero (< 10⁻⁸) and
  accuracy stays at chance.

## Results

### 1. Identifiability and photon budget
![Identifiability matrix](../figures/shg_identifiability.png)

- **R vs H** is invisible to moiré imaging. It is easy on the overlap region with any SHG
  modality (~10¹ photons), because aligned stacks are bright and anti-aligned ones nearly
  dark (0.08% of R at 1.1° from H, from the dipole model).
  - On separate monolayers, **only complex amplitude resolves it**: intensity fixes each
    layer modulo 60°.
  - Circular intensity from a single layer carries no orientation at all (|√2·a·e^{3iσθ}|²
    is constant).
- **Twist sign (homobilayer)** has three analytic results, all confirmed numerically:
  1. With identical layers and no interlayer phase, swapping the layers maps Δ → −Δ. **No
     measurement on the overlap can determine the sign.** It is only defined relative to a
     stacking order, which the optics must be able to see.
  2. Linear-polarization intensity, |Σₗ aₗ cos3(φ − θₗ)|², is invariant under r → r̄.
     So **conventional intensity never resolves the sign**, whatever the interlayer phase.
  3. Circular SHG gives |c±|² = 4[1 + cos(β ± 3Δ)], hence
     **I₊ − I₋ = −8 sin β · sin 3Δ**. This is antisymmetric in Δ, zero at Δ = 0, and
     controlled by the interlayer phase β, matching the qualitative behavior reported in the
     2024 paper. It needs ~10⁵ photons at β = 0.05 rad and 10²–10³ at β ≥ 0.5 rad.
     Separate monolayer regions (with known layer order) need ~10².
- **Point-group branches (MoS₂/WSe₂):** the two branches differ in |Δ| as well as sign.
  - Overlap intensity separates them only at second order (10⁴–10⁵ photons).
  - Complex amplitude separates them at first order when the materials' SHG phases
    differ (10² photons), but needs 10⁵ when they don't.
  - Separate monolayers: 10².

### 2. Fusion with the moiré pipeline (fair comparison, `scripts/shg_bayes.py`)
![Bayes](../figures/shg_bayes.png)

- **Setup:**
  - 600 simulated MoS₂/WSe₂ devices: twist up to 3°, isotropic process strain −30…+15% of
    the mismatch, anisotropic strain, mild disorder, image noise 0.5.
  - GPA's two strongest moiré peaks are mapped to every point-group branch; branches
    outside the simulated process window are discarded (1–3 remain per image).
  - Every rule picks among these same branches. Stacking is assumed R-type here, since
    R vs H is covered in section 1. SHG at 10³ photons per setting.

| Rule | 0–1° (n = 222) | 1–3° (n = 378) |
|---|---|---|
| Moiré, window prior (Stage 4) | 0.98 | 0.36 |
| Moiré, flat prior (expected) | 0.63 | 0.57 |
| SHG only: intensity, overlap | 0.67 | 0.58 |
| SHG only: complex amp., overlap, Δφ = 0 | 0.69 | 0.65 |
| SHG only: complex amp., overlap, Δφ = π/4 | 1.00 | 1.00 |
| SHG only: intensity, separate monolayers | 1.00 | 1.00 |
| Bayes (window prior × SHG), weak SHG (overlap, Δφ = 0) | 0.98 | 0.38–0.40 |
| Bayes (window prior × SHG), informative SHG | 1.00 | 1.00 |

Reading:
- With an **informative** SHG measurement, the right branch is chosen every time, whatever the prior.
- With a **weak** one, combining it with the prior keeps the in-window accuracy (98%) but
  cannot rescue a prior that is wrong for the population (twists beyond the window).
- The prior should therefore match how the stacks were actually made: Stage 4's window
  assumes near-aligned growth.

The first fusion experiment (`scripts/shg_fusion.py`, `results/shg_fusion.json`) is
superseded. Its moiré-only baseline chose among all branches (see the correction above).

### 3. Near-2H bilayers: where the quadrupole channel takes over
For a homobilayer rotated δ away from perfect anti-alignment, the dipole amplitude is
2|sin(3δ/2)| relative to a monolayer. Setting this equal to the quadrupole amplitude
√ε, using the paper's reported ε, gives a crossover of **δ\* ≈ 0.19° for 2H-TMD
(ε ≈ 10⁻⁴) and ≈ 0.06° for hBN (ε ≈ 10⁻⁵)**. Closer to the centrosymmetric stack than this,
orientation information must come from the quadrupole channel. That is the regime where
the 2026 paper's complex-amplitude method is essential. This is an order-of-magnitude
estimate: the two channels' relative phase and the quadrupole's angular form are not
modeled.

## Limitations (stated plainly)

- **No experimental data.** Neither paper's open version includes a data availability
  statement or raw data, and the Nature page could not be retrieved here. Every number above
  comes from a model.
- **Ideal detection.** Shot-noise-limited counting and homodyne detection with a perfect,
  phase-locked reference. Real setups add laser noise, reference-phase drift, imperfect
  polarization optics and background, so photon numbers are **lower bounds**.
- **Dipole-only bilayer model.** It ignores interlayer hybridization, local-field and
  substrate (Fresnel) factors, and quadrupole terms beyond the near-2H estimate. The
  material phase difference Δφ and the interlayer phase β are **free parameters**, not
  measured values. For a contacting bilayer the propagation phase is tiny: the 2024 paper's
  reported λ/2 ≈ 390 nm period in separation implies 2πh/390 nm ≈ 0.01 rad for h ≈ 0.65 nm.
  So in contacting stacks, β would have to come from the materials' resonance phases.
- **Twisted bilayer graphene keeps C₂z symmetry,** which per the 2026 paper suppresses the
  z-radiating quadrupole channel. This analysis therefore applies to TMD/hBN stacks, not to
  the Stage-3 graphene results.
- **Separate monolayer regions** require knowing which region belongs to which layer, and
  that both lie within the same strain/twist domain as the overlap.
- In real STM/TEM, local stacking contrast (e.g., AA vs AB′ registry) can differ between
  R and H moirés. Our moiré-scale image model (overlap of Bravais lattices) cannot show
  that, so "invisible to moiré imaging" holds for this image model and for purely
  geometric analysis such as GPA.

## Reproduce
```bash
python scripts/shg_identifiability.py      # ~5 min: checks + identifiability sweep
python scripts/shg_fusion.py               # superseded first fusion run (unfair baseline)
python scripts/shg_figures.py
python scripts/shg_bayes.py                # fair comparison incl. Bayes, ~20 s
```
Outputs: `results/shg_identifiability.json`, `results/shg_bayes.json`,
`figures/shg_{patterns,identifiability,bayes}.png` (and the superseded `shg_fusion.*`). A first fusion run used a strain
plausibility cutoff (1.2%) narrower than the simulated process window and capped accuracy
near 93%. It is kept as `results/shg_fusion_v1_cutoff_bug.json`.

## References
- H. Tang et al., *Forbidden second harmonics in centrosymmetric bilayer crystals*, arXiv:2601.08830 (2026).
- H. Tang et al., *On-chip multi-degree-of-freedom control of two-dimensional materials*, Nature 632, 1038 (2024); arXiv:2311.12030.
