# moiremap

**Mapping twist-angle disorder and heterostrain in moiré materials, with calibrated uncertainty.**

![Moiré image, true twist map, GPA, hybrid model, calibrated uncertainty and error](figures/headline.png)

Twisted bilayer graphene only shows its flat-band physics near the magic angle (~1.1°),
and real samples drift away from it: the twist wanders across the device and the
layers are strained unequally. `moiremap` takes a single moiré image (STM or dark-field
TEM at the moiré scale) and returns **pixel-wise maps of local twist angle and all three
heterostrain components, each with a calibrated 90% interval**.

Project page: `docs/index.html` (enable GitHub Pages from `/docs` to publish it).
**How the project evolved, stage by stage (including superseded results and failures): [HISTORY.md](HISTORY.md).**

## Key results

- **Strain kills the magic angle.** At the magic angle, 0.1% heterostrain widens the flat bands 5× (1.5 → 8.1 meV) and 0.5% widens them 26×.
- **Better maps than the standard method.** At noise 1.0 the hybrid cuts error relative to tuned GPA by 34% (twist), 39% (shear) and 10–11% (normal strains).
- **Honest error bars.** After noise-binned conformal calibration, 90% intervals cover the truth 89–90% of the time at every noise level tested; the raw network variances drift from 94% to 87%.

| Method (noise 1.0, interior MAE) | twist (deg) | e_xx (%) | e_yy (%) | e_xy (%) |
|---|---|---|---|---|
| GPA (mask tuned per noise level) | 0.0129 | 0.0236 | 0.0203 | 0.0200 |
| U-Net (image only) | **0.0080** | **0.0144** | 0.0413 | **0.0114** |
| **Hybrid: GPA + learned correction** | 0.0085 | 0.0212 | **0.0180** | 0.0123 |

![Accuracy vs noise](figures/accuracy_vs_noise.png)

| | |
|---|---|
| ![Coverage](figures/coverage.png) | ![Disorder recovery](figures/disorder_recovery.png) |

![Strain phase diagram](figures/strain_phase_diagram.png)

## Real materials: process strain in CVD / MOCVD / ALD-relevant heterobilayers

`moiremap/materials.py` holds published lattice constants for graphene, hBN, MoS2, WS2,
MoSe2 and WSe2 (each with its source), the lattice constants **measured in MOCVD-grown
WS2/WSe2 heterojunctions** (arXiv:1801.08053), and reported CVD/MOCVD/ALD routes.
A heterobilayer forms a moiré from its lattice mismatch alone, and that moiré **amplifies
process-induced strain**. The quantity to recover is the process strain: what growth,
transfer or ALD capping did to the stack beyond its natural mismatch.

![Screening](figures/hetero_screening.png)

- **Validation:** aligned graphene/hBN gives a 14.7 nm moiré, against ~14 nm measured.
- **Strain amplifier:** 0.1% strain in one layer changes the moiré period by 2–6% (20–55×) for the mismatch-dominated pairs.
- **MOCVD case:** with the measured WS2/WSe2 lattice constants, the aligned moiré grows from
  8.0 to 10.4 nm (30%). From one image at noise 0.75 the
  hybrid recovers the isotropic process strain as **-0.883% ± 0.042%** (90% interval)
  against **-0.884%** implied by the measurements (GPA: -0.882%).

![MOCVD case](figures/mocvd_case.png)

Per pair, noise 1.0, interior pixels:

| Pair | Mismatch (%) | Aligned moiré (nm) | Period change per 0.1% strain (aligned) | Process-strain MAE, GPA / hybrid (%) | Twist MAE, GPA / hybrid (deg) |
|---|---|---|---|---|---|
| graphene/hBN | 1.71 | 14.7 | -5.5% | 0.025 / 0.023 | 0.0152 / 0.0143 |
| MoS2/WSe2 | 3.66 | 9.0 | -2.6% | 0.027 / 0.024 | 0.0138 / 0.0138 |
| WS2/WSe2 | 4.09 | 8.0 | -2.4% | 0.032 / 0.029 | 0.0170 / 0.0174 |
| MoS2/MoSe2 | 3.85 | 8.5 | -2.5% | 0.025 / 0.022 | 0.0128 / 0.0121 |
| WS2/MoSe2 | 4.28 | 7.7 | -2.3% | 0.032 / 0.028 | 0.0160 / 0.0163 |
| WS2/MoS2 | 0.41 | 76.8 | -19.5% | 0.025 / 0.022 | 0.0144 / 0.0138 |

Honest read: for heterobilayers, GPA with the right prior is already strong. The learned
correction lowers process-strain error by about 10% and ties on twist; its main contribution
is calibrated intervals (coverage 83–95% across pairs and noise levels).

Physics that mattered:
- **Twist sign becomes measurable.** The known mismatch distinguishes J from −J.
- **Moiré-scale data are ambiguous up to the lattice point group.** For example,
  (+0.67°, +0.61%) and (−1.72°, −0.45%) give the same MoS2/WSe2 image. Both methods pick the
  branch most consistent with the process window, and stacks are studied near alignment
  (moiré rotation < 25°).
- **Small mismatches need precise constants.** Rounded graphene/hBN values (2.47/2.50 Å)
  would predict 20.6 nm instead of ~14 nm.

![Per-pair benchmark](figures/hetero_benchmark.png)

### Screening a whole database (JARVIS-DFT 2D)

`scripts/jarvis_screening.py` downloads the JARVIS-DFT 2D release from Hugging Face
(`colabfit/JARVIS_DFT_2D_3_12_2021`; cite Choudhary et al., https://doi.org/10.60732/8a437fac)
and screens every pair of its 331 unique hexagonal monolayers. The raw file stays in `data/`
(not committed); derived tables are in `results/`.

- 54,615 possible stacks → **9,109 with an imageable aligned moiré** (5.5–35 nm),
  1,743 semiconductor/semiconductor, 48 semiconducting TMD/TMD.
- Strain amplification for semiconductor pairs ranges from 6× to 96×.

![JARVIS screening](figures/jarvis_screening.png)

Most strain-sensitive semiconducting TMD stacks with an imageable moiré:

| TMD pair | Mismatch (%) | Aligned moiré (nm) | Amplification |
|---|---|---|---|
| ZrS2/PtSe2 | 1.12 | 33.4 | 82× |
| HfS2/ZrS2 | 1.22 | 30.1 | 76× |
| ZrTe2/PdTe2 | 1.35 | 29.5 | 69× |
| HfS2/SnS2 | 1.62 | 22.9 | 58× |
| ZrSe2/SnSe2 | 1.68 | 23.0 | 56× |
| ZrTe2/PtTe2 | 1.68 | 23.7 | 56× |
| SnSe2/ZrTe2 | 1.73 | 22.8 | 55× |
| SnS2/HfSe2 | 1.75 | 21.6 | 54× |

**DFT vs measured lattice constants.** Useful for choosing stacks, not for metrology:

| Material | JARVIS (Å) | Literature (Å) | Diff (%) |
|---|---|---|---|
| MoS2 | 3.188 | 3.166 | +0.69 |
| WS2 | 3.1912 | 3.153 | +1.21 |
| MoSe2 | 3.3234 | 3.288 | +1.08 |
| WSe2 | 3.3243 | 3.282 | +1.29 |
| graphene | 2.4642 | 2.462 | +0.09 |
| hBN | 2.5104 | 2.504 | +0.26 |

- graphene/hBN mismatch: JARVIS 1.87% vs literature 1.71%
- MoS2/WSe2 mismatch: JARVIS 4.28% vs literature 3.66%
- WS2/WSe2 mismatch: JARVIS 4.17% vs literature 4.09%
- MoS2/MoSe2 mismatch: JARVIS 4.25% vs literature 3.85%
- WS2/MoSe2 mismatch: JARVIS 4.14% vs literature 4.28%
- WS2/MoS2 mismatch: JARVIS -0.1% vs literature 0.41%

DFT errors move mismatches by up to ~0.6 percentage points and flip the sign for MoS2/WS2.
That is as large as the process strain being measured, so measured reference constants are needed.

### Materials the model has never seen

Run without retraining on six semiconductor pairs from JARVIS (lattice constants 3.56–3.80 Å,
outside the 2.46–3.17 Å training range):

- Accuracy transfers: process-strain error 0.038% (hybrid) vs 0.044% (GPA) at noise 1.0.
- Calibration does not: coverage drops to 69–90%.
- Recalibrating on 120 simulated images of each new pair (no real labels) restores
  87–92%.

![Zero-shot](figures/zero_shot.png)

### What moiré imaging cannot know, and what SHG can add (theory)

Moiré images fix the relative lattice deformation only up to the hexagonal point group: R vs H
stacking, homobilayer twist sign, and twist/strain branches stay ambiguous. Motivated by
arXiv:2601.08830 (complex-amplitude SHG of centrosymmetric bilayers) and Nature 632, 1038
(SHG circular dichroism in MEMS-twisted hBN), `moiremap/shg.py` and
`scripts/shg_identifiability.py` work out which SHG measurement resolves which ambiguity and
with how many photons (shot-noise limit). `scripts/shg_fusion.py` then fuses SHG with GPA's
branch candidates. **Theoretical analysis with synthetic data; no experimental data used.**

![SHG identifiability](figures/shg_identifiability.png)

- Outside the near-aligned window (1–3° twist), moiré-only branch choice is 36% (window prior) /
  57% (flat prior) correct; with simulated SHG from exposed monolayers, or complex-amplitude SHG
  when the materials' phases differ, 100% (`scripts/shg_bayes.py`, all rules on the same
  candidates). An earlier "16%" baseline was unfair and is kept as superseded.
- No overlap measurement can fix a homobilayer's twist sign without an interlayer phase;
  SHG-CD ∝ −8 sin β sin 3Δ.
- Write-up with assumptions and limits: [docs/shg_orientation.md](docs/shg_orientation.md).

## What's inside

| Piece | What it does | File |
|---|---|---|
| Heterostrained continuum model | Bistritzer–MacDonald TBG with layer strain tensors and pseudo-gauge fields; flat-band width over twist × strain | `moiremap/strain.py`, `scripts/strain_phase_diagram.py` |
| Disordered-moiré simulator | Smooth random displacement fields → moiré images plus exact, physically compatible twist/strain maps; STM-like artifacts | `moiremap/simulate.py` |
| GPA baseline | Geometric phase analysis (the standard microscopy method), mask width tuned per noise level | `moiremap/gpa.py` |
| U-Net | Per-pixel mean and variance (Gaussian NLL) | `moiremap/unet.py`, `scripts/train_unet.py` |
| Hybrid | GPA maps fed in as input; the network learns only a residual correction | `--hybrid --residual` |
| Conformal calibration | Split conformal, plus Mondrian (noise-binned, label-free noise score) | `moiremap/conformal.py` |
| Real materials | Lattice constants + process data with sources; screening; heterobilayer simulator, GPA with mismatch and process prior; hybrid | `moiremap/materials.py`, `moiremap/hetero.py`, `scripts/hetero_screening.py`, `scripts/evaluate_hetero.py` |
| Database screening | JARVIS-DFT 2D (Hugging Face) → all hexagonal pairs; validation vs literature; zero-shot test | `scripts/jarvis_screening.py`, `scripts/zero_shot.py` |
| Moiré + SHG (theory) | D3h SHG forward model; identifiability and photon budgets; fusion with GPA branches | `moiremap/shg.py`, `scripts/shg_{identifiability,fusion,figures}.py` |
| Benchmark + site | All numbers and figures; site is generated from `results/benchmark.json` | `scripts/evaluate.py`, `scripts/build_site.py` |

## Reproduce

Runs on a laptop CPU (~20 min per network).

```bash
pip install -r requirements.txt
python scripts/strain_phase_diagram.py                                   # physics figure
python scripts/train_unet.py                                             # image-only U-Net
python scripts/train_unet.py --hybrid --residual --out results/hybrid_res.pt
python scripts/evaluate.py                                               # benchmark + figures
python scripts/hetero_screening.py                                       # real-materials screening
python scripts/train_unet.py --hetero --residual --out results/hetero_res.pt
python scripts/evaluate_hetero.py                                        # per-pair benchmark + MOCVD case
python scripts/jarvis_screening.py                                       # JARVIS-DFT 2D from Hugging Face
python scripts/zero_shot.py                                              # unseen materials + recalibration
python scripts/build_site.py                                             # docs/index.html
```

Trained weights are included in `results/`, so `evaluate.py` runs right away.

## Findings worth knowing

- **A plain U-Net can't measure e_yy.** In the moiré geometry, e_yy mostly shows up as a
  slight rotation of the whole moiré lattice (about 1° per 0.05% strain). A CNN measures
  local spacing well but not absolute orientation that finely, so its e_yy predictions
  collapse toward the mean (error vs. truth correlation −0.55). GPA measures orientation
  directly from Fourier peak positions. The fix is the hybrid model.
- **Plain concatenation isn't enough.** Giving the network GPA maps as extra inputs
  recovers e_yy but loses the U-Net's twist accuracy. Predicting a *residual on top of GPA*
  works better. The concatenation ablation is in `results/ablation_concat_hybrid.json`.
- **Raw network variances are not calibrated.** They over-cover on clean images and
  under-cover on noisy ones, and plain conformal only fixes the average.
  Calibrating separately by an image-derived noise score holds coverage near 90% at
  every noise level inside the calibrated range.

## Limitations

- Everything is simulated. Real STM/TEM data will include artifacts not modeled here
  (tip changes, atomic reconstruction, drift).
- Coverage is marginal over images and pixels within each noise bin, not per pixel, and
  it degrades beyond the calibrated noise range.
- The twist sign is invisible in a moiré image, so twist is reported as positive.
- The MOCVD lattice constants were measured in lateral heterojunctions; here they serve as a
  plausible process state for a vertical stack.
- Heterobilayer coverage was calibrated by noise level, not by material pair, so per-pair coverage varies.
- The heterostrain band model neglects the Pauli-matrix rotation and strain-induced
  velocity anisotropy.

## Next steps

1. Run on published STM / 4D-STEM images of twisted bilayer graphene and fine-tune on a small labeled set.
2. Active measurement: use the uncertainty maps to choose where to scan next.
3. Calibrate per material pair, and add thermal-expansion mismatch from growth temperature as an explicit process model.

## Related

- [twistlab](https://github.com/juye0nn/twistlab): a self-driving desktop twistronics rig (RL + Bayesian optimization + CNN perception).

## References

- R. Bistritzer & A. H. MacDonald, *PNAS* 108, 12233 (2011): continuum model.
- Z. Bi, N. F. Q. Yuan & L. Fu, *PRB* 100, 035448 (2019): heterostrain in TBG.
- A. Uri et al., *Nature* 581, 47 (2020): mapping twist-angle disorder.
- N. P. Kazmierczak et al., *Nature Materials* 20, 956 (2021): strain fields in TBG.
- M. J. Hÿtch, E. Snoeck & R. Kilaas, *Ultramicroscopy* 74, 131 (1998): geometric phase analysis.
- JARVIS-DFT 2D: K. Choudhary et al., npj Comput. Mater. 6, 173 (2020); ColabFit release https://doi.org/10.60732/8a437fac.
- Lattice constants: arXiv:2205.01250 (MoS2, WS2, MoSe2, WSe2); arXiv:2501.16567 (graphene, hBN).
- MOCVD WS2/WSe2 strain mapping: arXiv:1801.08053.
- ALD high-k on MoS2 and strain: arXiv:2305.07933, arXiv:1211.4136. Wafer-scale MoS2 routes: Nanoscale Adv. 3, 2117 (2021).
- A. N. Angelopoulos & S. Bates, "A Gentle Introduction to Conformal Prediction" (2021).

MIT license.
