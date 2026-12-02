# Agent handoff: moiremap

For any agent (human, Claude, Codex) joining this repository. Read this first, then
`HISTORY.md` for how the project got here. **Last updated:** 2026-12-02, ~01:45 PT (Stage 6 complete and merged).

Goal for this session (≈9 h): one defensible research contribution, aimed at Prof. Yuan
Cao's lab (UC Berkeley). It extends moiré twist/strain estimation with **complex-amplitude
nonlinear spectroscopy**, motivated by Tang et al., *Forbidden second harmonics in
centrosymmetric bilayer crystals*, arXiv:2601.08830 (2026), and Tang et al., *On-chip
multi-degree-of-freedom control of two-dimensional materials*, Nature 632, 1038 (2024)
(open version arXiv:2311.12030).

---

## 1. Current status (on `main`, all pushed)

| Stage | What exists | Key result | Files |
|---|---|---|---|
| 1 | twistlab (separate repo) | magic angle 1.08°; PPO ≈ PID; CNN 1.75% period error | github.com/juye0nn/twistlab |
| 3 | Twisted-graphene disorder mapping | Hybrid (GPA + learned correction) beats tuned GPA by 34% (twist), 39% (shear) at noise 1.0; Mondrian conformal coverage 88–90% | `moiremap/{simulate,gpa,unet,conformal}.py`, `scripts/{train_unet,evaluate}.py` |
| 3 | Heterostrain band model | 0.1% heterostrain widens flat bands ~5× | `moiremap/{bands,strain}.py`, `scripts/strain_phase_diagram.py` |
| 4 | Real-material heterobilayers, process strain | MOCVD WS2/WSe2 case: −0.883% ± 0.042% recovered vs −0.884%; GPA needs a process-window prior (point-group ambiguity) | `moiremap/{materials,hetero}.py`, `scripts/{hetero_screening,evaluate_hetero}.py` |
| 5 | JARVIS-DFT 2D screening (Hugging Face) | 9,109 imageable stacks; DFT vs measured lattice constants differ up to 1.3%; zero-shot accuracy transfers, coverage restored by simulation recalibration | `scripts/{jarvis_screening,zero_shot}.py` |
| 6 | Moiré + SHG identifiability (theory, synthetic) | R/H, twist sign and point-group branches: which SHG modality resolves each, photon budgets; fair comparison (same candidates): moiré-only 36% (window prior) / 57% (flat) → 100% with informative SHG outside the window; Bayes keeps 98–100% inside | `moiremap/shg.py`, `scripts/shg_{identifiability,fusion,figures}.py`, `docs/shg_orientation.md` |

Everything is **simulated or derived from published constants**. No experimental images
have been analyzed. Do not describe any result as experimentally validated.

## 2. Stage 6 (done, merged from branch `shg-orientation`)

**Stage 6: what moiré imaging cannot determine, and which nonlinear-optical measurement can.**

- Branch `shg-orientation` (worktree `../moiremap-shg`), merged into `main`. Files:
  - `moiremap/shg.py` (new): SHG forward model (dipole D3h layers, coherent bilayer sum,
    linear/circular/complex-amplitude detection, optional quadrupole floor).
  - `scripts/shg_identifiability.py` (new): symmetry checks + photon-budget classification.
  - `docs/shg_orientation.md` (new): the write-up, with assumptions and limits.
  - `results/shg_*.json`, `figures/shg_*.png` (new files only).
- Checks pass (closed forms vs tensor 4e-15; 60°/120° periodicities; ±3θ circular phase;
  moiré wavevectors identical for Δ and Δ+60°). Results summarized in `docs/shg_orientation.md`
  and HISTORY.md Stage 6.
- Stage 6c (branch `shg-bayes`, merged): Bayesian prior × SHG; found and corrected an unfair
  baseline in the first fusion run (`scripts/shg_fusion.py` now marked superseded).
- Open: near-2H quadrupole regime beyond the order-of-magnitude estimate (needs the SI tensor).

### Scientific question
Moiré-scale images fix the relative deformation J of two lattices only **up to the
hexagonal point group** (and, for homobilayers, up to J → −J). Concretely:
1. **R vs H stacking** (relative rotation Δ vs Δ + 60°) gives an identical moiré.
2. **Twist sign** in homobilayers is invisible.
3. **Point-group branches**: e.g. MoS2/WSe2 (+0.67°, +0.61% strain) and (−1.72°, −0.45%)
   give the same image (found in Stage 4).
Which of these can be resolved by (a) conventional polarization-resolved SHG intensity,
(b) circular-polarization SHG (SHG-CD, as in the 2024 paper), (c) complex-amplitude
homodyne SHG ("CANS", 2026 paper), and how many signal photons does each need?

## 3. Scientific assumptions and unresolved issues

Assumptions (all to be stated in the write-up):
- Each noncentrosymmetric layer is a D3h dipole emitter: parallel-channel amplitude
  ∝ a·cos 3(φ − θ), perpendicular ∝ −a·sin 3(φ − θ); circular channels ∝ a·e^{±3iθ}
  (consistent with the cos²3θ law and the e^{±3iθ} geometric phase quoted in arXiv:2601.08830).
- A bilayer's dipole SHG is the coherent sum of the layer amplitudes; the interlayer
  propagation phase and the material phase difference enter through the complex ratio
  r = a₂/a₁.
- The quadrupole channel in centrosymmetric stacks is modeled only through its reported
  relative strength (~10⁻⁴ for bilayer 2H-TMDs, ~10⁻⁵ for bilayer hBN, intensity) and its
  reported 120°-periodic (C3) pattern. **Its tensor form is in the paper's SI, which was
  not available here**, so its relative phase is treated as an unknown nuisance.
- Detection is shot-noise limited: Poisson counts for intensity; for homodyne, Gaussian
  noise of variance 1/4 per quadrature (photon units) with an ideal phase-locked reference.
  Real setups add technical noise, so photon numbers are lower bounds.

Unresolved / open:
- No raw data from either paper is available in this session (no availability statement
  found in the open versions; the Nature page could not be fetched). All SHG results are
  theoretical.
- Twisted bilayer **graphene** keeps C2z symmetry, which per arXiv:2601.08830 suppresses
  the z-radiating quadrupole channel. SHG is therefore not expected to fix TBG's twist
  sign. The SHG analysis targets TMD/hBN stacks.
- Moiré-imaging limitations from earlier stages still apply: simulated images only;
  per-pair conformal coverage varies; DFT lattice constants are too imprecise for
  process-strain metrology.

## 4. Proposed next experiments (after Stage 6)

1. Joint inference: feed SHG likelihoods into the GPA branch choice in place of the process-window prior.
2. Near-2H bilayers: the dipole SHG vanishes as the stack approaches centrosymmetry;
   estimate the crossover twist below which the quadrupole channel dominates.
3. Real data: STM/4D-STEM moiré images and raw SHG polarimetry, if any can be found with a license.
4. Per-material-pair conformal calibration for heterobilayers.

## 5. Tasks for an independent Codex agent (no conflicts with Claude's work)

Work on **your own branch** (`codex/<task>`), or a worktree; add **new files only**; do not
modify `results/`, `figures/`, `docs/index.html`, `HISTORY.md`, or any file listed in §2.
Open a PR or leave a report file; Claude will merge.

1. **Independent physics review of Stage 6** (`codex/review-shg`): check `moiremap/shg.py`
   and `docs/shg_orientation.md` against first principles: D3h tensor and sign conventions,
   rotation, circular basis, the CD formula −8 sin β sin 3Δ, the homodyne noise model
   (variance 1/4 per quadrature), and the GLRT with nuisance orientation. Please also try to
   **break the claims**: e.g. does adding local-field/Fresnel factors or a quadrupole term
   change any "not identifiable" cell? Write findings to `reviews/REVIEW_shg.md`.
2. **Unit tests for existing modules** (`codex/tests`): `tests/test_*.py` with pytest for
   `moire_period` (graphene/hBN ≈ 14.7 nm), `gpa_hetero` on noise-free images, the
   heterostrain band model at ε = 0 matching `bands.py`, and the moiré-image invariance
   under the lattice point group (J → SᵀJ).
3. **Data survey** (`codex/data-survey`): look for openly licensed raw data: STM/TEM/4D-STEM
   moiré images of twisted TMD/graphene, or polarization-resolved SHG of 2D bilayers.
   Record URL, license, format and size in `reviews/DATA_SURVEY.md`. Download nothing large.
4. **Independent reproduction** (`codex/repro`): run §6 commands on a clean checkout and
   report any number that differs from `results/*.json` by more than run-to-run noise.

## 6. Reproduce existing results (CPU only; Python 3.11+)

```bash
git clone https://github.com/juye0nn/moiremap && cd moiremap
pip install -r requirements.txt            # numpy scipy matplotlib scikit-learn torch pandas pyarrow
# (the site builder also needs: pip install markdown)

# Stage 3: twisted graphene
python scripts/strain_phase_diagram.py                                  # ~1 min
python scripts/train_unet.py                                            # ~20 min (weights already in results/)
python scripts/train_unet.py --hybrid --out results/hybrid.pt           # ablation, ~22 min
python scripts/train_unet.py --hybrid --residual --out results/hybrid_res.pt   # ~22 min
python scripts/evaluate.py                                              # ~1.5 min

# Stage 4: real-material heterobilayers
python scripts/hetero_screening.py                                      # seconds
python scripts/train_unet.py --hetero --residual --out results/hetero_res.pt   # ~23 min
python scripts/evaluate_hetero.py                                       # ~1 min

# Stage 5: JARVIS-DFT 2D (downloads ~5 MB from huggingface.co into data/)
python scripts/jarvis_screening.py
python scripts/zero_shot.py                                             # ~3 min

# Stage 6: moiré + SHG (theory)
python scripts/shg_identifiability.py      # ~5 min (SHG_TRIALS=120)
FUSION_DEVICES=600 python scripts/shg_fusion.py   # ~1 min (superseded first run, kept for the record)
python scripts/shg_figures.py
python scripts/shg_bayes.py                          # ~20 s, fair comparison + Bayes

# Figures for the history page, then the site
python scripts/history_figures.py
python scripts/build_site.py                                            # writes docs/index.html, docs/history.html
```

Notes: training uses fixed seeds but CPU thread scheduling can change the last digits;
`evaluate*.py` reuse the committed weights, so skip training to reproduce the tables
exactly. Commits are authored as `juye0nn`; please do not add AI co-author trailers.
