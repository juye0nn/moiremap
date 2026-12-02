# How this project evolved

A running log, in order. Earlier results are kept here even after they were
superseded, with the reason they changed. New work is **appended as a new stage**;
nothing below is rewritten except to fix factual errors.

Each stage has the same parts: the question, what was built, the numbers at the time,
what went wrong or turned out to be limited, and what changed next. **On camera** notes
are for the video journal: the one-line story and what to show.

---

## Stage 0: Picking a direction

**Question.** What self-directed project would catch the attention of a 2D-materials lab,
specifically Yuan Cao's group at Berkeley (twisted/moiré materials, on-chip twist
micromachines, moiré photonics, second-harmonic generation)?

**Decision.** Twist angle is the lab's control knob, so build something where twist is
the knob too: a desktop rig with two printed lattices and a motor, plus simulation.
Then add ML and RL so the project isn't only a demo.

**On camera:** "Their lab twists atoms with a micromachine. I'm going to build the
macroscopic version on my desk." Show the lab's publication list and a moiré made by
overlapping two printed sheets by hand.

---

## Stage 1: twistlab, a self-driving desktop twistronics rig 

Repo: [twistlab](https://github.com/juye0nn/twistlab).

**Built.**

- A continuum (Bistritzer–MacDonald) band-structure model of twisted bilayer graphene.
- Bayesian optimization to find the magic angle.
- A Gymnasium environment of the rig (twist + slide motors, unknown pivot, backlash,
  gear error), with RL (PPO) compared against a PID controller.

- A CNN that reads moiré period and fringe phase from camera frames.
- Arduino firmware and a real-hardware wrapper.

**Numbers and what went wrong along the way.**

| Piece | First attempt | Problem | Fix | Result |
|---|---|---|---|---|
| Band model | flattest bands at ~1.2° | Fermi-velocity choice (v_F ≈ 0.8×10⁶ m/s) | v_F ≈ 0.9×10⁶ m/s, w0/w1 = 0.8 | magic angle **1.08°** (experiment ~1.1°) |
| Bayesian optimization | | | | < 1 meV in ~6–8 calculations; a 20-point grid never gets below 3.3 meV |
| RL training | SAC, ~120 steps/s | far too slow on a 2-core CPU | PPO, ~4,000 steps/s | 1M steps in ~4 min |
| RL vs PID | | | | PPO 95% success, PID 98%, both median 15 steps; random 5% |
| Camera CNN | 21% period error, 0.84 rad phase error | a conv+pool net can't see *absolute* fringe position | CoordConv + target standardization | **1.75%** period, **0.032 rad** phase |

**Honest read at the time.** RL matched a tuned PID but didn't beat it. The defensible
claim is that it learned the job without being given the physics.

**What changed next.** It was a strong demo but not a research question. The next step
was to aim at a real problem that materials labs have.

**On camera:** the agent-rollout GIF (pattern locks onto the target) and the magic-angle
sweep GIF. The CNN fix makes a good "aha" moment: the network was blind to *where* the
fringes were.

---

## Stage 2: Sharpening the question

**Question.** Real twisted devices are never uniform. The twist wanders and the layers
are strained unequally. Can ML map that disorder from one image, **with error bars you
can trust**, and do better than the standard microscopy method?

**Plan.** (1) Heterostrain physics, (2) ML characterization with calibrated
uncertainty, (3) self-driving measurement, (4) other materials. Goals 1–2 were done
overnight in a new repo, moiremap.

**On camera:** explain twist-angle disorder with the moiré slider on the project page.

---

## Stage 3: moiremap v1, mapping disorder in twisted graphene 

### 3.0 Physics and simulator

- **Heterostrain band model:** at the magic angle, **0.1% heterostrain widens the flat
  bands ~5× (1.5 → 8.1 meV); 0.5% widens them ~26×.**

- **Simulator bug:** the first disorder fields were ~100× too weak. The rotation term
  used gradients where it needed the Laplacian of the stream function. Fixed by
  normalizing local twist directly.

- **Baseline:** geometric phase analysis (GPA), tuned per noise level. Very accurate in
  the interior (0.004° on clean images) but with edge artifacts, so all errors are
  measured on the interior.

### 3a. First neural network (plain U-Net)
![Stage 3a](figures/history/stage3a_unet_vs_gpa.png)

- Better than GPA on twist and shear at high noise, e.g. at noise 1.0, twist
  0.0080° vs 0.0129°.

- **Failure:** e_yy error stuck at ~0.04% at every noise level, worse than GPA. Its
  errors were anti-correlated with the truth (r = −0.55), so it was guessing the mean.

- **Why:** in the moiré geometry, e_yy shows up mostly as a tiny *rotation of the whole
  moiré lattice*. CNNs measure local spacing well but absolute orientation poorly; GPA
  reads it directly from Fourier peak positions.

### 3b. Are the error bars honest?
![Stage 3b](figures/history/stage3b_coverage_unet.png)

- The network's own uncertainty, taken at face value: coverage drifted from ~96% on clean
  images to ~82% on noisy ones.

- One conformal calibration fixed the *average* but not the trend (~95% → 77%).
- Calibrating **per noise level**, using a noise score computed from the image itself
  (Mondrian conformal), flattened it: first to 86–91% with 300 calibration images, then
  to **88–90%** with 1,000.

### 3c. Combining physics and learning
![Stage 3c](figures/history/stage3c_hybrid_versions.png)

- **Hybrid v1** (GPA maps as extra inputs): recovered e_yy but *lost* the U-Net's twist
  accuracy (0.0074° vs 0.0043° on clean images). It was re-learning GPA from scratch.
  Kept as an ablation: `results/ablation_concat_hybrid.json`.

- **Hybrid v2** (predict a *correction* to GPA): best or tied on twist and e_yy at every
  noise level. At noise 1.0, error vs tuned GPA: **−34% twist, −39% shear, −10–11% normal
  strains.**

**On camera:** the e_yy failure is the best story in the project. The network can't
"see" one strain component, the physics explains why, and the fix is to let
physics do the first pass. Show stage3c side by side with the headline map
(true / GPA / hybrid).

---

## Stage 4: Real materials and process strain

**Question.** Make it relevant to semiconductor processing (CVD, MOCVD, ALD): use
real lattice constants and recover **process strain**, meaning what growth, transfer or
ALD capping did beyond a stack's natural mismatch.

**Data.** Published lattice constants for graphene, hBN, MoS₂, WS₂, MoSe₂ and WSe₂, plus
lattice constants **measured in MOCVD-grown WS₂/WSe₂** (3.1% mismatch vs 4.5% relaxed).
Sources are listed in `moiremap/materials.py`.

**What went wrong, in order.**

**1. Rounded constants gave the wrong physics.** With 2.47/2.50 Å, aligned graphene/hBN
gave a 20.6 nm moiré instead of the measured ~14 nm. With precise values (2.462/2.504 Å)
it gives **14.7 nm**. This is now an automatic check in the code.

**2. GPA failed on mismatched pairs** (twist errors of 0.4–1°). The causes were real
physics, uncovered one at a time. Each bar group below is one material pair; each color
is one version of the fix.

![Stage 4](figures/history/stage4_gpa_fixes.png)

- **v2:** twist rotates a mismatch moiré by a *magnified* angle. Past ~30°, the hexagonal
  pattern's 60° symmetry makes a mirrored solution identical. Fix: study near-aligned stacks.
- **v3:** that limit must use the *actual* mismatch after process strain, not the nominal one.
- **v4:** even then, moiré-scale data fix the deformation only **up to the lattice's
  symmetry group**. Example: (+0.67°, +0.61%) and (−1.72°, −0.45%) give the same MoS₂/WSe₂
  image, so no method can separate them from the image alone. Fix: choose the branch most
  consistent with the expected process window. **Zero failures** after that.

**3. Bonus physics.** In a heterobilayer the known mismatch makes the **twist sign
measurable**, which a homobilayer can't reveal.

**Results.**

- The moiré is a **strain amplifier**: 0.1% strain changes the period by 2–6% (20–55×).
- MOCVD case: the measured state stretches the WS₂/WSe₂ moiré from 8.0 to 10.4 nm.
  From one noisy image, the model recovers **−0.883% ± 0.042%** against −0.884%.

- Across six pairs: process-strain error 0.022–0.032%, twist error 0.012–0.017° at noise 1.0.

**Honest read.** Here GPA with the right prior is already strong. The learned
correction adds only ~10%; its main value is calibrated error bars (83–95% per pair).

**On camera:** "A 0.9% change in the crystal becomes a 30% change in the pattern." Show
the MOCVD figure (relaxed vs MOCVD images). The ambiguity story also works well:
two different physical states that produce the identical picture.

---

## Stage 5: A whole materials database 

**Change.** Hugging Face access was enabled, so the hand-picked list was replaced by
the **JARVIS-DFT 2D** database (929 monolayers, 331 unique hexagonal ones).

**What went wrong.** WS₂ and WSe₂ looked "missing" until it turned out the database
writes formulas alphabetically ("S2W"). Fixed with conventional names.

**Results.**

- 54,615 possible stacks → **9,109 imageable**, 1,743 semiconductor/semiconductor,
  48 semiconducting TMD/TMD. Amplification ranges from 6× to 96×.

- **DFT vs measured constants:** differences of up to 1.3% per material. This shifts
  mismatches by up to 0.6 points and flips the MoS₂/WS₂ sign. Lesson: databases are
  for choosing stacks; metrology needs measured references.

- **Unseen materials** (lattice constants outside the training range): accuracy
  transfers (0.038% vs GPA 0.044%), but error-bar coverage falls to 69–90%.
  **Recalibrating on 120 simulated images** of each new pair restores 87–92%, with no
  real labels needed.

**On camera:** the scatter of 9,109 stacks, and then the moment the model meets
materials it has never seen. Accuracy holds; honesty about uncertainty needs a fix.

---

## Stage 6: What moiré imaging cannot know, and which SHG measurement can

**Question.** Building on two Cao-lab papers (complex-amplitude SHG of centrosymmetric
bilayers, arXiv:2601.08830; MEMS-twisted hBN with SHG circular dichroism, Nature 632, 1038),
can nonlinear optics resolve the crystallographic ambiguities that moiré imaging leaves?
Constraint: a lightweight, physically justified proof of concept, with no network training.

**Data check.** No raw data were available from either paper (no availability statement
in the open versions; the Nature page couldn't be fetched). The work is a **theoretical
analysis with synthetic data**, labeled as such.

**Built.**

- A D3h SHG forward model (`moiremap/shg.py`), with closed forms checked against the
  tensor code (4×10⁻¹⁵).
- An identifiability and photon-budget sweep (likelihood-ratio tests, shot-noise limit).
- Fusion with the GPA branch candidates on 600 simulated MoS₂/WSe₂ images.

![Stage 6 identifiability](figures/shg_identifiability.png)

**Findings.**

- **R vs H stacking** is invisible to moiré imaging (same Bravais lattice). It's easy on
  the overlap with any SHG; on separate monolayers only complex amplitude resolves it.
- **Twist sign:** with identical layers and no interlayer phase, *no* overlap measurement
  can tell. Linear-polarization intensity never can. SHG-CD goes as **−8 sin β sin 3Δ**,
  matching the 2024 paper's qualitative findings.
- **Point-group branches (Stage 4's MoS₂/WSe₂ case):** resolved with ~10² photons from
  separate monolayers, or by complex amplitude when the materials' SHG phases differ;
  otherwise it takes 10⁴–10⁵.
- **Fusion:** outside the near-aligned window (1–3° twist), moiré-only branch choice is
  right 36% (window prior) or 57% (flat prior) of the time; with informative SHG it's 100%.
  *(First reported as "16% → 97–100%"; see 6c below.)*
- **Near-2H:** the quadrupole channel dominates within ~0.19° (TMD) / ~0.06° (hBN) of
  anti-alignment (an estimate from the paper's reported ratios).

![Stage 6 fusion (superseded, see 6c)](figures/shg_fusion.png)

**What went wrong.** The first fusion run capped at ~93% accuracy. The strain-plausibility
cutoff (1.2%) was narrower than the simulated process window, so ~9% of true states were
filtered out. Fixed to the window's actual bound; the buggy result is kept as
`results/shg_fusion_v1_cutoff_bug.json`.

**Honest read.** These are model predictions under ideal shot-noise-limited detection,
with free parameters (material phase difference, interlayer phase). Inside the window,
uninformative SHG is worse than the prior, so the two should be combined, not swapped.
Twisted bilayer graphene keeps C₂z, so this applies to TMD/hBN stacks rather than to Stage 3.

### 6c. Correcting an unfair comparison, and combining prior + SHG

A follow-up that combined the process prior and the SHG likelihood (Bayes) exposed a
problem in the first fusion experiment. The SHG rule chose among strain-plausible
branches only, but the moiré-only baseline chose among *all* branches. The baseline was
handicapped: at 2–3° it scored 16% instead of 67%. With both rules given the same
candidates, the numbers are:

- Outside the window (1–3°): moiré only 36% (window prior) / 57% (flat prior); informative
  SHG 100%; weak SHG (overlap, no material phase difference) 58–65%.
- Combining prior and SHG keeps 98–100% inside the window for every modality, so SHG
  never hurts there. It cannot rescue a prior that is wrong for the population when the
  SHG is weak (38–40% outside the window).

![Stage 6c](figures/shg_bayes.png)

The original fusion result and figure are kept (`results/shg_fusion.json`,
`figures/shg_fusion.png`) and marked superseded.

**On camera:** the polar-plot figure. Two orientations look identical in ordinary SHG,
then the complex amplitude's sign tells them apart; and the moiré is identical while the
SHG is 1,000× dimmer. Then the fusion result, and the correction: checking our own
baseline and finding it was unfair is part of the story.

Full write-up: [docs/shg_orientation.md](docs/shg_orientation.md).

---

## What hasn't changed (the through-line)

1. Always compare against the method labs actually use (GPA, PID), tuned to be as strong as possible.
2. Report error bars, and check that they're true.
3. When something fails, find the physics reason before patching it.
4. Say plainly when the learned part isn't the hero.

## Open next steps

- Real microscope images (published STM / 4D-STEM data), the biggest remaining gap.
- Use uncertainty maps to decide where to scan next.
- Model thermal-expansion mismatch from growth temperature explicitly.

## Visual assets for the vlog
| Asset | Where |
|---|---|
| Agent locking onto a moiré (GIF) | twistlab `figures/agent_rollout.gif` |
| Bands flattening at the magic angle (GIF) | twistlab `figures/magic_sweep.gif` |
| Live moiré slider | project page (top) |
| Bayesian optimization vs grid | twistlab `figures/magic_angle_bo_1d.png` |
| Strain kills the magic angle | `figures/strain_phase_diagram.png` |
| True vs GPA vs hybrid map | `figures/headline.png` |
| The e_yy failure and the fix | `figures/history/stage3a_unet_vs_gpa.png`, `stage3c_hybrid_versions.png` |
| Honest error bars | `figures/history/stage3b_coverage_unet.png`, `figures/coverage.png` |
| GPA fixes on real materials | `figures/history/stage4_gpa_fixes.png` |
| MOCVD case | `figures/mocvd_case.png` |
| 9,109 stacks | `figures/jarvis_screening.png` |
| Unseen materials | `figures/zero_shot.png` |
| SHG patterns: the 60° ambiguity and how the sign resolves it | `figures/shg_patterns.png` |
| Which ambiguity each SHG measurement resolves | `figures/shg_identifiability.png` |
| Moiré + SHG, fair comparison and Bayes (36–57% → 100%) | `figures/shg_bayes.png` |
| First fusion run (superseded, unfair baseline) | `figures/shg_fusion.png` |
