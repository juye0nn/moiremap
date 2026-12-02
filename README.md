# moiremap

**Mapping twist-angle disorder and heterostrain in moiré materials, with calibrated uncertainty.**

![Moiré image, true twist map, GPA, hybrid model, calibrated uncertainty and error](figures/headline.png)

Twisted bilayer graphene only shows its flat-band physics near the magic angle (~1.1°),
and real samples drift away from it: the twist wanders across the device and the
layers are strained unequally. `moiremap` takes a single moiré image (STM or dark-field
TEM at the moiré scale) and returns **pixel-wise maps of local twist angle and all three
heterostrain components, each with a calibrated 90% interval**.

Project page: `docs/index.html` (enable GitHub Pages from `/docs` to publish it).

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

## What's inside

| Piece | What it does | File |
|---|---|---|
| Heterostrained continuum model | Bistritzer–MacDonald TBG with layer strain tensors and pseudo-gauge fields; flat-band width over twist × strain | `moiremap/strain.py`, `scripts/strain_phase_diagram.py` |
| Disordered-moiré simulator | Smooth random displacement fields → moiré images plus exact, physically compatible twist/strain maps; STM-like artifacts | `moiremap/simulate.py` |
| GPA baseline | Geometric phase analysis (the standard microscopy method), mask width tuned per noise level | `moiremap/gpa.py` |
| U-Net | Per-pixel mean and variance (Gaussian NLL) | `moiremap/unet.py`, `scripts/train_unet.py` |
| Hybrid | GPA maps fed in as input; the network learns only a residual correction | `--hybrid --residual` |
| Conformal calibration | Split conformal, plus Mondrian (noise-binned, label-free noise score) | `moiremap/conformal.py` |
| Benchmark + site | All numbers and figures; site is generated from `results/benchmark.json` | `scripts/evaluate.py`, `scripts/build_site.py` |

## Reproduce

Runs on a laptop CPU (~20 min per network).

```bash
pip install -r requirements.txt
python scripts/strain_phase_diagram.py                                   # physics figure
python scripts/train_unet.py                                             # image-only U-Net
python scripts/train_unet.py --hybrid --residual --out results/hybrid_res.pt
python scripts/evaluate.py                                               # benchmark + figures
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
- The heterostrain band model neglects the Pauli-matrix rotation and strain-induced
  velocity anisotropy.

## Next steps

1. Run on published STM / 4D-STEM images of twisted bilayer graphene and fine-tune on a small labeled set.
2. Active measurement: use the uncertainty maps to choose where to scan next.
3. Extend to heterobilayers (lattice-mismatch moiré) using lattice constants from C2DB / JARVIS.

## Related

- [twistlab](https://github.com/juye0nn/twistlab): a self-driving desktop twistronics rig (RL + Bayesian optimization + CNN perception).

## References

- R. Bistritzer & A. H. MacDonald, *PNAS* 108, 12233 (2011): continuum model.
- Z. Bi, N. F. Q. Yuan & L. Fu, *PRB* 100, 035448 (2019): heterostrain in TBG.
- A. Uri et al., *Nature* 581, 47 (2020): mapping twist-angle disorder.
- N. P. Kazmierczak et al., *Nature Materials* 20, 956 (2021): strain fields in TBG.
- M. J. Hÿtch, E. Snoeck & R. Kilaas, *Ultramicroscopy* 74, 131 (1998): geometric phase analysis.
- A. N. Angelopoulos & S. Bates, "A Gentle Introduction to Conformal Prediction" (2021).

MIT license.
