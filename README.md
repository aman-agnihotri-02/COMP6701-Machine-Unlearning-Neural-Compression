# Machine Unlearning in Neural Compression

We trained a 784-256-32-256-784 MLP autoencoder on MNIST in JAX, then asked it to forget selected training images. **Exact retraining** gives us a baseline by training a new model without those images. **Capped NegGrad+** starts from the existing weights. It keeps training on retained images and raises error on a forgotten image while its error is below τ, the original model’s mean error on unseen validation images. A **membership-inference attack** tests whether the edited model still treats forgotten and unseen images differently.

The implementation uses the Python standard library, NumPy, SciPy, Matplotlib and JAX for data loading, training, unlearning, evaluation and plotting. We train all models from scratch.

The [report](report/main.pdf) follows the course's NeurIPS template, with a five-page main body, an appendix and the completed checklist. It includes Table 1 and Figures 2 and 3. An [editable Word copy](report/main.docx) is also available. All tables and figures appear below.

## Setup

```bash
python3.14 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

On the first run, the data loader downloads the original MNIST IDX files from a public mirror into `data/` and verifies their published MD5 checksums.

## Reproducing the results

Run the commands from the repository root. We measured the times on a 10-core Apple M5 using its CPU only. The estimates include training.

| What | Command | CPU time |
|---|---|---|
| Unit tests and correctness checks | `.venv/bin/python -m unittest discover -s tests -t .` | ~2 s |
| Leakage check (seed 0) | `.venv/bin/python -m src.run_experiments leakage` | ~15 s |
| Tuning of steps and λ (seed 0, validation data only) | `.venv/bin/python -m src.run_experiments tune` | ~10 s |
| Main grid: 4 forget sizes × seeds 1–5 (Tables 1–5, Figures 1, 2, 4, 5, 7, 8) | `.venv/bin/python -m src.run_experiments grid` | ~11 min |
| Strength sweep (Table 6, Figure 3) | `.venv/bin/python -m src.run_experiments sweep` | ~3 min |
| Post-hoc run with steps scaled to the forget-set size (Table 8, dotted line in Figure 2) | `.venv/bin/python -m src.run_experiments scaled` | ~0.5 min |
| Class-level extension (Table 7, Figure 6) | `.venv/bin/python -m src.run_experiments classlevel` | ~2.5 min |
| Attack-feature, difficulty and latent-shift analyses (Tables 9–11) | `.venv/bin/python -m src.feature_analysis` | ~30 s |
| All tables (Markdown, LaTeX, `report/numbers.tex` and the tables in this README) | `.venv/bin/python -m src.tables` | seconds |
| All figures | `.venv/bin/python -m src.plots` | ~20 s |
| Report PDF | `cd report && tectonic main.tex` | ~10 s |
| **Everything, in order** | `.venv/bin/python -m src.run_experiments all && .venv/bin/python -m src.feature_analysis && .venv/bin/python -m src.tables && .venv/bin/python -m src.plots` | ~16 min |
| **Table 1 from scratch, checked against the saved results** | `.venv/bin/python -m src.run_experiments table1` | ~4 min |

The experiment runner reuses models in `checkpoints/` when their settings match. The `table1` command always trains fresh models for the 10% forget set and seeds 1–5. It stops if a metric differs from `results/main.csv` by more than 1e-6. On the same CPU with the same package versions, JAX reproduced the saved metrics exactly.

### Fresh-clone check

We followed this README in a fresh clone, created a virtual environment, installed the pinned packages and verified the downloaded MNIST files. All 18 unit tests passed. The full pipeline (`run_experiments all`, `feature_analysis`, `tables` and `plots`) took about 16 minutes. It reused the saved seed-1 models and trained the rest. The results CSVs, figures, `configs/tuned.json` and `results/leakage.json` matched the saved outputs apart from wall-clock times. We then ran `run_experiments table1` to retrain all 20 models behind Table 1. In under four minutes it reproduced every saved metric exactly. Every retraining run logged `PASS` on the forget-set check. Other CPUs or BLAS builds may differ in the last few digits.

## Presentation

The [12-slide presentation](presentation/unlearning_presentation.pptx) has speaker notes for a talk of about six and a half minutes. Jaswant presents slides 1–4 and 10, Aman slides 5–7 and 11, and Nidhi slides 8, 9 and 12.

## Team

| Member | Role | Code |
|---|---|---|
| Jaswant Singh | Modelling and unlearning; testing and extension with Aman | `data.py`, `model.py`, `optim.py`, `train.py`, `unlearn.py`; `tests/test_data_model.py`, `tests/test_optim.py`, `tests/test_unlearn.py`; the digit-3 experiment |
| Aman Agnihotri | Evaluation and attacks; testing and extension with Jaswant | `metrics.py`, `attack.py`, `feature_analysis.py`; `tests/test_attack.py`; the same-digit attack for the digit-3 experiment |
| Nidhi Bhatia | Experiments and reporting | `run_experiments.py`, `tables.py`, `plots.py`; the LaTeX report build |

The contribution statement at the end of the report says what each of us implemented, ran and wrote.

## Repository layout

```
configs/default.json    fixed settings from the brief; configs/tuned.json is written by `tune`
src/config.py           settings loader and project paths
src/data.py             MNIST download and parsing, fixed splits, forget/retain indices
src/model.py            autoencoder initialization and forward pass
src/optim.py            Adam and global-norm clipping
src/train.py            training of the original and retrained models
src/unlearn.py          capped NegGrad+
src/metrics.py          MSE, PSNR, output disagreement, parameter distance
src/attack.py           attack features, logistic regression, ROC and AUC
src/run_experiments.py  leakage check, tuning, main grid, sweep, scaled run, class-level extension
src/feature_analysis.py single-feature attacks, difficulty quintiles, latent and output shift
src/tables.py           all tables, report/numbers.tex and the tables in this README
src/plots.py            all figures
tests/                  unit tests and correctness checks
indices/                published split and forget-set indices
checkpoints/            saved parameters and training metadata (seed 1 of every configuration)
results/                results CSVs, ROC and MSE curves, leakage.json, assertions.log
figures/                all figures, as PDF and PNG
report/                 LaTeX source in the course NeurIPS template (with checklist), the compiled PDF and a Word copy
presentation/           slides for the recorded presentation
```

## Data, splits and seeds

We split the official 60,000 MNIST training images once (`split_seed = 0`), reserving 50,000 for training and 10,000 for validation. The files `indices/split_train_idx.npy` and `indices/split_val_idx.npy` store positions in the official training file. The 10,000 official test images serve as unseen data.

We select 500, 2,500, 5,000 or 10,000 images for deletion (1%, 5%, 10% or 20% of the training set). Each `indices/forget_idx_<size>_<seed>.npy` file stores positions within the 50,000-image training set. All remaining images form the retain set. Seed *s* fixes the initial weights, forget-set draw and batch order for training and unlearning. The original and exact retrained models share their initial weights. A second retrain on the same retained data uses seed *s* + 100 to measure variation between retrains. We reserve seed 0 for the leakage check and tuning, then use seeds 1–5 for the main results. When an index file already exists, the loader regenerates the indices and checks that they match.

## Correctness checks

- Each retraining run checks that its training indices exclude the forget set. Every entry in `results/assertions.log` reads `PASS`.
- `tests/test_unlearn.py` checks that ascent contributes zero gradient at or above τ. At an exact tie, `jnp.minimum` would pass half the gradient. When every forgotten sample reaches the cap, the update reduces to the retain-set gradient.
- `tests/test_optim.py` checks Adam against its closed form on a quadratic and under a constant gradient. It also compares 200 updates with a float64 implementation and tests global-norm clipping.
- `tests/test_attack.py` compares ROC AUC with SciPy’s normalized Mann–Whitney statistic, including scores with ties.
- `tests/test_data_model.py` covers IDX parsing, disjoint splits, deterministic forget sets, He initialization and saving and loading parameters.
- Figures 1, 5 and 7 compare reconstructions, per-image errors and latent norms across models using the same underlying images.

## Results

The main tables report means and sample standard deviations across seeds 1–5. `python -m src.tables` builds the tables from the CSVs in `results/`. `python -m src.plots` generates the figures.

Only the 5% forget set passed all four pre-registered criteria (Table 5). Unlearning ran about 20 times faster than exact retraining and kept retained-image error within 3% of the original at every size. At the tuned 10% size, attack AUC was 0.514 after unlearning and 0.493 after retraining, a gap 0.001 beyond our tolerance. The 1% set over-forgot, while the 20% set under-forgot.

1. **Forget-set size changes how often an image is sampled.** The expected number of draws per image is the step count times 128, divided by the number of forgotten images. At 1% that gives 128 draws per image. At 20% it gives 6.4. In a post-hoc run, we scaled the steps to keep this average constant (Table 8). The AUC curve flattened, but only the 5% set passed.
2. **A single cap treats easy and hard digits differently.** The hardest digits show the strongest signs of memorization, yet most start above τ and contribute little to ascent. Easy digits start below τ and can end up harder to reconstruct than if they had never been seen. These errors partly cancel in the mean (Tables 9 and 10). At 10%, the MSE-only attack matched retraining, while combining error and latent features still exposed a membership signal.

When we removed every training 3, error on unseen 3s came close to the retrained model’s error. The edited model still reconstructed training 3s better than unseen 3s, and attack AUC rose to 0.571 (Table 7 and Figure 6).

### Table 1: main results, 10% forget set
<!-- table:table1_main_10pct -->
| Metric | Original | Retrained | Unlearned | Seed ref. |
|---|---|---|---|---|
| Retain MSE (×10⁻³) | 6.614 ± 0.402 | 6.507 ± 0.551 | 6.635 ± 0.534 | 6.707 ± 0.246 |
| Forget MSE (×10⁻³) | 6.606 ± 0.383 | 7.159 ± 0.620 | 7.014 ± 0.551 | 7.402 ± 0.261 |
| Test MSE (×10⁻³) | 6.980 ± 0.435 | 6.910 ± 0.624 | 7.060 ± 0.571 | 7.143 ± 0.237 |
| Retain PSNR (dB) | 22.69 ± 0.25 | 22.75 ± 0.35 | 22.50 ± 0.44 | 22.62 ± 0.14 |
| Forget PSNR (dB) | 22.69 ± 0.22 | 22.41 ± 0.32 | 22.16 ± 0.41 | 22.27 ± 0.16 |
| Test PSNR (dB) | 22.51 ± 0.26 | 22.55 ± 0.37 | 22.28 ± 0.44 | 22.41 ± 0.13 |
| Forget MIA AUC (logistic) | 0.552 ± 0.007 | 0.493 ± 0.005 | 0.514 ± 0.003 | 0.492 ± 0.010 |
| Forget MIA AUC (MSE threshold) | 0.518 ± 0.007 | 0.484 ± 0.009 | 0.484 ± 0.005 | 0.484 ± 0.008 |
<!-- /table -->

### Table 2: all forget-set sizes
<!-- table:table2_forget_sizes -->
| Forget set | Model | Retain MSE (×10⁻³) | Forget MSE (×10⁻³) | Test MSE (×10⁻³) | Retain PSNR (dB) | Forget PSNR (dB) | Test PSNR (dB) | Forget MIA AUC (logistic) | Forget MIA AUC (MSE threshold) |
|---|---|---|---|---|---|---|---|---|---|
| 500 (1%) | Original | 6.614 ± 0.399 | 6.571 ± 0.530 | 6.980 ± 0.435 | 22.69 ± 0.25 | 22.77 ± 0.31 | 22.51 ± 0.26 | 0.535 ± 0.018 | 0.519 ± 0.008 |
| 500 (1%) | Retrained | 6.462 ± 0.520 | 6.960 ± 0.507 | 6.847 ± 0.567 | 22.78 ± 0.34 | 22.57 ± 0.35 | 22.59 ± 0.35 | 0.493 ± 0.015 | 0.490 ± 0.010 |
| 500 (1%) | Seed ref. | 6.330 ± 0.431 | 6.886 ± 0.511 | 6.719 ± 0.446 | 22.87 ± 0.29 | 22.62 ± 0.29 | 22.67 ± 0.28 | 0.486 ± 0.017 | 0.490 ± 0.009 |
| 500 (1%) | Unlearned | 6.789 ± 0.417 | 8.367 ± 0.600 | 7.186 ± 0.456 | 22.29 ± 0.26 | 21.00 ± 0.28 | 22.09 ± 0.27 | 0.361 ± 0.017 | 0.327 ± 0.019 |
| 2500 (5%) | Original | 6.614 ± 0.403 | 6.587 ± 0.347 | 6.980 ± 0.435 | 22.69 ± 0.25 | 22.71 ± 0.22 | 22.51 ± 0.26 | 0.548 ± 0.003 | 0.518 ± 0.010 |
| 2500 (5%) | Retrained | 6.497 ± 0.298 | 7.118 ± 0.325 | 6.894 ± 0.327 | 22.76 ± 0.19 | 22.44 ± 0.20 | 22.56 ± 0.20 | 0.493 ± 0.005 | 0.485 ± 0.010 |
| 2500 (5%) | Seed ref. | 6.496 ± 0.189 | 7.149 ± 0.263 | 6.927 ± 0.227 | 22.75 ± 0.11 | 22.42 ± 0.16 | 22.53 ± 0.13 | 0.492 ± 0.009 | 0.486 ± 0.011 |
| 2500 (5%) | Unlearned | 6.795 ± 0.483 | 7.426 ± 0.466 | 7.214 ± 0.515 | 22.31 ± 0.37 | 21.76 ± 0.33 | 22.09 ± 0.37 | 0.474 ± 0.010 | 0.450 ± 0.008 |
| 5000 (10%) | Original | 6.614 ± 0.402 | 6.606 ± 0.383 | 6.980 ± 0.435 | 22.69 ± 0.25 | 22.69 ± 0.22 | 22.51 ± 0.26 | 0.552 ± 0.007 | 0.518 ± 0.007 |
| 5000 (10%) | Retrained | 6.507 ± 0.551 | 7.159 ± 0.620 | 6.910 ± 0.624 | 22.75 ± 0.35 | 22.41 ± 0.32 | 22.55 ± 0.37 | 0.493 ± 0.005 | 0.484 ± 0.009 |
| 5000 (10%) | Seed ref. | 6.707 ± 0.246 | 7.402 ± 0.261 | 7.143 ± 0.237 | 22.62 ± 0.14 | 22.27 ± 0.16 | 22.41 ± 0.13 | 0.492 ± 0.010 | 0.484 ± 0.008 |
| 5000 (10%) | Unlearned | 6.635 ± 0.534 | 7.014 ± 0.551 | 7.060 ± 0.571 | 22.50 ± 0.44 | 22.16 ± 0.41 | 22.28 ± 0.44 | 0.514 ± 0.003 | 0.484 ± 0.005 |
| 10000 (20%) | Original | 6.608 ± 0.392 | 6.632 ± 0.433 | 6.980 ± 0.435 | 22.69 ± 0.25 | 22.68 ± 0.27 | 22.51 ± 0.26 | 0.549 ± 0.003 | 0.518 ± 0.002 |
| 10000 (20%) | Retrained | 6.774 ± 0.347 | 7.502 ± 0.396 | 7.224 ± 0.391 | 22.56 ± 0.21 | 22.20 ± 0.22 | 22.34 ± 0.23 | 0.493 ± 0.003 | 0.485 ± 0.002 |
| 10000 (20%) | Seed ref. | 6.897 ± 0.092 | 7.676 ± 0.068 | 7.401 ± 0.044 | 22.49 ± 0.06 | 22.11 ± 0.04 | 22.25 ± 0.04 | 0.494 ± 0.005 | 0.485 ± 0.002 |
| 10000 (20%) | Unlearned | 6.464 ± 0.387 | 6.716 ± 0.431 | 6.901 ± 0.433 | 22.69 ± 0.26 | 22.48 ± 0.28 | 22.46 ± 0.28 | 0.531 ± 0.005 | 0.502 ± 0.002 |
<!-- /table -->

### Table 3: timing
<!-- table:table3_timing -->
| Forget set | Original training (s) | Exact retraining (s) | Seed-ref. retraining (s) | Unlearning (s) | Speedup vs retraining |
|---|---|---|---|---|---|
| 500 (1%) | 14.9 ± 1.3 | 15.2 ± 0.2 | 15.1 ± 0.2 | 0.64 ± 0.01 | 24× |
| 2500 (5%) | 14.9 ± 1.3 | 14.7 ± 0.1 | 14.6 ± 0.1 | 0.65 ± 0.02 | 23× |
| 5000 (10%) | 14.9 ± 1.3 | 14.0 ± 0.2 | 13.8 ± 0.1 | 0.65 ± 0.02 | 21× |
| 10000 (20%) | 14.9 ± 1.3 | 12.4 ± 0.2 | 12.4 ± 0.1 | 0.66 ± 0.01 | 19× |
<!-- /table -->

### Table 4: output disagreement and parameter distance from the retrained model
We compare each model’s outputs and parameters with exact retraining. The second retrain gives a reference for seed-to-seed variation. For the noise baseline, we add Gaussian noise to each original reconstruction until its error matches the unlearned model’s error on that image. The last column gives the resulting disagreement with retraining.
<!-- table:table4_distances -->
| Forget set | Quantity (vs retrained model) | Unlearned | Original | Seed ref. (noise floor) | Same-MSE noise baseline |
|---|---|---|---|---|---|
| 500 (1%) | output disagreement, forget | 3.502 ± 0.254 | 2.535 ± 0.181 | 2.809 ± 0.079 | 4.025 ± 0.226 |
| 500 (1%) | output disagreement, retain | 2.568 ± 0.180 | 2.401 ± 0.163 | 2.524 ± 0.085 | – |
| 500 (1%) | output disagreement, test | 2.845 ± 0.208 | 2.667 ± 0.190 | 2.809 ± 0.083 | – |
| 500 (1%) | parameter distance ‖θ − θ_retrained‖₂ | 100.44 ± 5.99 | 100.36 ± 5.98 | 130.34 ± 3.65 | – |
| 2500 (5%) | output disagreement, forget | 2.949 ± 0.198 | 2.562 ± 0.142 | 2.812 ± 0.127 | 3.304 ± 0.202 |
| 2500 (5%) | output disagreement, retain | 2.524 ± 0.183 | 2.391 ± 0.132 | 2.452 ± 0.089 | – |
| 2500 (5%) | output disagreement, test | 2.818 ± 0.221 | 2.662 ± 0.166 | 2.750 ± 0.118 | – |
| 2500 (5%) | parameter distance ‖θ − θ_retrained‖₂ | 101.64 ± 6.66 | 101.58 ± 6.66 | 129.56 ± 3.78 | – |
| 5000 (10%) | output disagreement, forget | 2.700 ± 0.238 | 2.525 ± 0.230 | 2.991 ± 0.133 | 2.957 ± 0.278 |
| 5000 (10%) | output disagreement, retain | 2.372 ± 0.216 | 2.332 ± 0.221 | 2.614 ± 0.134 | – |
| 5000 (10%) | output disagreement, test | 2.662 ± 0.242 | 2.600 ± 0.243 | 2.922 ± 0.116 | – |
| 5000 (10%) | parameter distance ‖θ − θ_retrained‖₂ | 97.46 ± 7.83 | 97.41 ± 7.83 | 127.00 ± 4.13 | – |
| 10000 (20%) | output disagreement, forget | 2.645 ± 0.057 | 2.654 ± 0.082 | 2.949 ± 0.130 | 2.864 ± 0.074 |
| 10000 (20%) | output disagreement, retain | 2.348 ± 0.056 | 2.421 ± 0.082 | 2.540 ± 0.118 | – |
| 10000 (20%) | output disagreement, test | 2.655 ± 0.079 | 2.705 ± 0.102 | 2.882 ± 0.143 | – |
| 10000 (20%) | parameter distance ‖θ − θ_retrained‖₂ | 96.17 ± 4.49 | 96.13 ± 4.49 | 122.46 ± 3.71 | – |
<!-- /table -->

### Table 5: success criteria, fixed in advance
<!-- table:table5_success_criteria -->
| Forget set | Forget AUC, unlearned vs retrained (±0.02 or within ref. range) | Retain MSE vs original (≤ +10%) | Forget MSE vs retrained (within ±10%) | Unlearning time / retraining time (≤ 10%) | Overall |
|---|---|---|---|---|---|
| 500 (1%) | 0.361 vs 0.493 (ref 0.486): **FAIL** | +2.7%: pass | +20.2%: **FAIL** | 4.2%: pass | **failure** |
| 2500 (5%) | 0.474 vs 0.493 (ref 0.492): pass | +2.7%: pass | +4.3%: pass | 4.4%: pass | **success** |
| 5000 (10%) | 0.514 vs 0.493 (ref 0.492): **FAIL** | +0.3%: pass | -2.0%: pass | 4.7%: pass | **failure** |
| 10000 (20%) | 0.531 vs 0.493 (ref 0.494): **FAIL** | -2.2%: pass | -10.5%: **FAIL** | 5.3%: pass | **failure** |
<!-- /table -->

### Table 6: strength sweep (10% forget set; steps × λ × learning rate)
<!-- table:table6_strength_sweep -->
| lr | steps | λ | Retain MSE (×10⁻³) | vs original | Forget MSE (×10⁻³) | vs retrained | Forget MIA AUC | Frac. forget below τ |
|---|---|---|---|---|---|---|---|---|
| 3e-05 | 50 | 0.25 | 6.322 ± 0.409 | -4.4% | 6.326 ± 0.390 | -11.6% | 0.551 ± 0.006 | 0.67 |
| 3e-05 | 50 | 0.5 | 6.336 ± 0.410 | -4.2% | 6.346 ± 0.391 | -11.4% | 0.551 ± 0.006 | 0.67 |
| 3e-05 | 50 | 1 | 6.394 ± 0.413 | -3.3% | 6.416 ± 0.394 | -10.4% | 0.550 ± 0.006 | 0.67 |
| 3e-05 | 50 | 2 | 7.742 ± 0.581 | +17.1% | 7.779 ± 0.562 | +8.7% | 0.543 ± 0.006 | 0.52 |
| 3e-05 | 100 | 0.25 | 6.288 ± 0.404 | -4.9% | 6.299 ± 0.385 | -12.0% | 0.551 ± 0.006 | 0.68 |
| 3e-05 | 100 | 0.5 | 6.300 ± 0.405 | -4.7% | 6.321 ± 0.386 | -11.7% | 0.550 ± 0.006 | 0.67 |
| 3e-05 | 100 | 1 | 6.365 ± 0.408 | -3.8% | 6.408 ± 0.389 | -10.5% | 0.548 ± 0.006 | 0.67 |
| 3e-05 | 100 | 2 | 8.019 ± 0.562 | +21.2% | 8.092 ± 0.542 | +13.0% | 0.536 ± 0.004 | 0.48 |
| 3e-05 | 200 | 0.25 | 6.257 ± 0.404 | -5.4% | 6.279 ± 0.386 | -12.3% | 0.550 ± 0.006 | 0.68 |
| 3e-05 | 200 | 0.5 | 6.271 ± 0.405 | -5.2% | 6.309 ± 0.387 | -11.9% | 0.549 ± 0.006 | 0.68 |
| 3e-05 | 200 | 1 | 6.353 ± 0.413 | -3.9% | 6.430 ± 0.397 | -10.2% | 0.545 ± 0.006 | 0.66 |
| 3e-05 | 200 | 2 | 8.208 ± 0.557 | +24.1% | 8.336 ± 0.556 | +16.4% | 0.529 ± 0.004 | 0.44 |
| 3e-05 | 500 | 0.25 | 6.224 ± 0.402 | -5.9% | 6.274 ± 0.385 | -12.4% | 0.548 ± 0.006 | 0.68 |
| 3e-05 | 500 | 0.5 | 6.240 ± 0.403 | -5.6% | 6.321 ± 0.387 | -11.7% | 0.546 ± 0.006 | 0.67 |
| 3e-05 | 500 | 1 | 6.377 ± 0.422 | -3.6% | 6.536 ± 0.409 | -8.7% | 0.538 ± 0.005 | 0.65 |
| 3e-05 | 500 | 2 | 8.185 ± 0.557 | +23.8% | 8.428 ± 0.562 | +17.7% | 0.519 ± 0.003 | 0.40 |
| 0.0001 | 50 | 0.25 | 6.303 ± 0.404 | -4.7% | 6.322 ± 0.386 | -11.7% | 0.551 ± 0.006 | 0.67 |
| 0.0001 | 50 | 0.5 | 6.325 ± 0.404 | -4.4% | 6.358 ± 0.387 | -11.2% | 0.549 ± 0.006 | 0.67 |
| 0.0001 | 50 | 1 | 6.437 ± 0.414 | -2.7% | 6.501 ± 0.400 | -9.2% | 0.546 ± 0.006 | 0.66 |
| 0.0001 | 50 | 2 | 8.103 ± 0.528 | +22.5% | 8.204 ± 0.521 | +14.6% | 0.533 ± 0.003 | 0.47 |
| 0.0001 | 100 | 0.25 | 6.278 ± 0.400 | -5.1% | 6.313 ± 0.381 | -11.8% | 0.549 ± 0.007 | 0.68 |
| 0.0001 | 100 | 0.5 | 6.302 ± 0.396 | -4.7% | 6.359 ± 0.376 | -11.2% | 0.547 ± 0.006 | 0.67 |
| 0.0001 | 100 | 1 | 6.440 ± 0.402 | -2.6% | 6.550 ± 0.387 | -8.5% | 0.542 ± 0.005 | 0.65 |
| 0.0001 | 100 | 2 | 8.159 ± 0.565 | +23.4% | 8.337 ± 0.578 | +16.5% | 0.526 ± 0.003 | 0.45 |
| 0.0001 | 200 | 0.25 | 6.253 ± 0.403 | -5.5% | 6.313 ± 0.386 | -11.8% | 0.547 ± 0.006 | 0.68 |
| 0.0001 | 200 | 0.5 | 6.276 ± 0.404 | -5.1% | 6.372 ± 0.388 | -11.0% | 0.544 ± 0.006 | 0.67 |
| 0.0001 | 200 | 1 | 6.462 ± 0.431 | -2.3% | 6.652 ± 0.420 | -7.1% | 0.534 ± 0.005 | 0.64 |
| 0.0001 | 200 | 2 | 8.175 ± 0.554 | +23.6% | 8.455 ± 0.569 | +18.1% | 0.516 ± 0.003 | 0.40 |
| 0.0001 | 500 | 0.25 | 6.225 ± 0.401 | -5.9% | 6.337 ± 0.388 | -11.5% | 0.543 ± 0.005 | 0.67 |
| 0.0001 | 500 | 0.5 | 6.256 ± 0.406 | -5.4% | 6.435 ± 0.394 | -10.1% | 0.536 ± 0.005 | 0.66 |
| 0.0001 | 500 | 1 | 6.635 ± 0.534 | +0.3% | 7.014 ± 0.551 | -2.0% | 0.514 ± 0.003 | 0.60 |
| 0.0001 | 500 | 2 | 8.115 ± 0.567 | +22.7% | 8.588 ± 0.589 | +20.0% | 0.496 ± 0.002 | 0.33 |
| 0.0003 | 50 | 0.25 | 6.362 ± 0.396 | -3.8% | 6.403 ± 0.380 | -10.6% | 0.549 ± 0.007 | 0.67 |
| 0.0003 | 50 | 0.5 | 6.419 ± 0.394 | -2.9% | 6.489 ± 0.382 | -9.4% | 0.546 ± 0.006 | 0.66 |
| 0.0003 | 50 | 1 | 6.689 ± 0.424 | +1.1% | 6.823 ± 0.421 | -4.7% | 0.539 ± 0.005 | 0.62 |
| 0.0003 | 50 | 2 | 8.442 ± 0.558 | +27.6% | 8.640 ± 0.580 | +20.7% | 0.524 ± 0.005 | 0.38 |
| 0.0003 | 100 | 0.25 | 6.350 ± 0.406 | -4.0% | 6.423 ± 0.388 | -10.3% | 0.546 ± 0.006 | 0.66 |
| 0.0003 | 100 | 0.5 | 6.407 ± 0.415 | -3.1% | 6.523 ± 0.401 | -8.9% | 0.541 ± 0.006 | 0.65 |
| 0.0003 | 100 | 1 | 6.742 ± 0.447 | +1.9% | 6.970 ± 0.442 | -2.6% | 0.529 ± 0.006 | 0.60 |
| 0.0003 | 100 | 2 | 8.295 ± 0.616 | +25.4% | 8.609 ± 0.641 | +20.3% | 0.513 ± 0.005 | 0.38 |
| 0.0003 | 200 | 0.25 | 6.344 ± 0.392 | -4.1% | 6.460 ± 0.373 | -9.8% | 0.542 ± 0.005 | 0.66 |
| 0.0003 | 200 | 0.5 | 6.402 ± 0.391 | -3.2% | 6.585 ± 0.372 | -8.0% | 0.535 ± 0.004 | 0.64 |
| 0.0003 | 200 | 1 | 6.882 ± 0.538 | +4.0% | 7.260 ± 0.550 | +1.4% | 0.514 ± 0.003 | 0.57 |
| 0.0003 | 200 | 2 | 8.158 ± 0.565 | +23.3% | 8.628 ± 0.593 | +20.5% | 0.498 ± 0.003 | 0.36 |
| 0.0003 | 500 | 0.25 | 6.309 ± 0.404 | -4.6% | 6.506 ± 0.393 | -9.1% | 0.534 ± 0.005 | 0.65 |
| 0.0003 | 500 | 0.5 | 6.379 ± 0.406 | -3.6% | 6.690 ± 0.398 | -6.5% | 0.521 ± 0.004 | 0.63 |
| 0.0003 | 500 | 1 | 6.944 ± 0.538 | +5.0% | 7.566 ± 0.575 | +5.7% | 0.486 ± 0.003 | 0.52 |
| 0.0003 | 500 | 2 | 8.050 ± 0.532 | +21.7% | 8.766 ± 0.564 | +22.4% | 0.470 ± 0.004 | 0.29 |
<!-- /table -->

### Table 7: class-level unlearning (all training images of the digit 3)
<!-- table:table7_class_level -->
| Model | Retain MSE (×10⁻³) | Forget MSE (×10⁻³) | Test MSE (×10⁻³) | Retain PSNR (dB) | Forget PSNR (dB) | Test PSNR (dB) | Forget MIA AUC (logistic) | Forget MIA AUC (MSE threshold) |
|---|---|---|---|---|---|---|---|---|
| Original | 6.511 ± 0.386 | 7.512 ± 0.528 | 6.980 ± 0.435 | 22.81 ± 0.24 | 21.68 ± 0.32 | 22.51 ± 0.26 | 0.562 ± 0.008 | 0.515 ± 0.006 |
| Retrained | 6.277 ± 0.271 | 11.892 ± 0.627 | 7.186 ± 0.336 | 22.96 ± 0.17 | 19.64 ± 0.22 | 22.44 ± 0.18 | 0.487 ± 0.007 | 0.472 ± 0.001 |
| Seed ref. | 6.178 ± 0.270 | 11.812 ± 0.662 | 7.094 ± 0.286 | 23.03 ± 0.19 | 19.66 ± 0.25 | 22.50 ± 0.17 | 0.476 ± 0.007 | 0.468 ± 0.005 |
| Unlearned | 6.184 ± 0.382 | 10.951 ± 0.717 | 7.073 ± 0.453 | 23.09 ± 0.26 | 19.76 ± 0.29 | 22.55 ± 0.27 | 0.571 ± 0.009 | 0.534 ± 0.005 |
<!-- /table -->

### Table 8: steps scaled with forget-set size (post-hoc)
<!-- table:table8_scaled_steps_posthoc -->
| Forget set | Steps | Forget AUC, unlearned vs retrained | Retain MSE vs original | Forget MSE vs retrained | Time / retraining | Overall |
|---|---|---|---|---|---|---|
| 500 (1%) | 50 | 0.470 vs 0.493: **FAIL** | +1.0%: pass | +3.4%: pass | 0.5%: pass | **failure** |
| 2500 (5%) | 250 | 0.501 vs 0.493: pass | +0.7%: pass | -0.7%: pass | 2.3%: pass | **success** |
| 5000 (10%) | 500 | 0.514 vs 0.493: **FAIL** | +0.3%: pass | -2.0%: pass | 5.0%: pass | **failure** |
| 10000 (20%) | 1000 | 0.518 vs 0.493: **FAIL** | -0.5%: pass | -7.3%: pass | 10.9%: **FAIL** | **failure** |
<!-- /table -->

### Table 9: which attack feature carries the remaining signal? (10% forget set)
We use the attack training data to decide which direction of each feature score indicates membership, then score forgotten images against test images. At 10%, the individual features show little separation after unlearning. The four features together retain a signal (Table 1).
<!-- table:table9_feature_auc -->
| Single-feature attack | Original | Retrained | Seed ref. | Unlearned |
|---|---|---|---|---|
| per-sample MSE | 0.518 ± 0.007 | 0.484 ± 0.009 | 0.484 ± 0.008 | 0.484 ± 0.005 |
| mean |residual| | 0.508 ± 0.007 | 0.484 ± 0.008 | 0.485 ± 0.007 | 0.487 ± 0.007 |
| latent L2 norm | 0.504 ± 0.017 | 0.498 ± 0.022 | 0.506 ± 0.019 | 0.504 ± 0.018 |
| latent variance | 0.504 ± 0.015 | 0.500 ± 0.021 | 0.506 ± 0.019 | 0.504 ± 0.015 |
<!-- /table -->

### Table 10: forget-set error by difficulty (all forget-set sizes)
We rank images by their error under the seed reference, which never trained on them. A ratio below 1 in the original/retrained column means the original reconstructed that group better. The largest advantage appears among hard digits, most of which start above τ. In the easiest group, unlearning raises average error above retraining.
<!-- table:table10_difficulty -->
| Forget set | Difficulty quintile (seed ref. MSE; Q1 easiest) | Retrained MSE (×10⁻³) | Original / retrained MSE | Unlearned / retrained MSE | Frac. with original MSE < τ (receive ascent) |
|---|---|---|---|---|---|
| 500 (1%) | Q1 | 2.17 ± 0.27 | 0.958 ± 0.070 | 2.937 ± 0.495 | 1.00 |
| 500 (1%) | Q2 | 4.33 ± 0.36 | 0.981 ± 0.091 | 1.685 ± 0.193 | 0.99 |
| 500 (1%) | Q3 | 6.16 ± 0.35 | 0.962 ± 0.098 | 1.214 ± 0.120 | 0.88 |
| 500 (1%) | Q4 | 8.28 ± 0.71 | 0.959 ± 0.114 | 1.000 ± 0.116 | 0.36 |
| 500 (1%) | Q5 | 13.86 ± 1.05 | 0.924 ± 0.117 | 0.915 ± 0.116 | 0.03 |
| 2500 (5%) | Q1 | 2.22 ± 0.12 | 0.974 ± 0.057 | 1.788 ± 0.330 | 1.00 |
| 2500 (5%) | Q2 | 4.61 ± 0.26 | 0.956 ± 0.078 | 1.232 ± 0.099 | 0.99 |
| 2500 (5%) | Q3 | 6.30 ± 0.27 | 0.950 ± 0.082 | 1.099 ± 0.096 | 0.86 |
| 2500 (5%) | Q4 | 8.51 ± 0.43 | 0.930 ± 0.080 | 0.967 ± 0.088 | 0.37 |
| 2500 (5%) | Q5 | 13.94 ± 0.62 | 0.899 ± 0.074 | 0.891 ± 0.074 | 0.03 |
| 5000 (10%) | Q1 | 2.29 ± 0.11 | 0.960 ± 0.057 | 1.415 ± 0.332 | 1.00 |
| 5000 (10%) | Q2 | 4.63 ± 0.31 | 0.950 ± 0.055 | 1.079 ± 0.056 | 0.99 |
| 5000 (10%) | Q3 | 6.35 ± 0.44 | 0.942 ± 0.061 | 1.021 ± 0.059 | 0.86 |
| 5000 (10%) | Q4 | 8.59 ± 0.77 | 0.928 ± 0.058 | 0.941 ± 0.057 | 0.35 |
| 5000 (10%) | Q5 | 13.93 ± 1.52 | 0.903 ± 0.064 | 0.887 ± 0.063 | 0.03 |
| 10000 (20%) | Q1 | 2.37 ± 0.12 | 0.922 ± 0.071 | 1.067 ± 0.089 | 1.00 |
| 10000 (20%) | Q2 | 4.87 ± 0.29 | 0.905 ± 0.068 | 0.955 ± 0.073 | 0.99 |
| 10000 (20%) | Q3 | 6.69 ± 0.39 | 0.904 ± 0.075 | 0.928 ± 0.078 | 0.85 |
| 10000 (20%) | Q4 | 9.00 ± 0.49 | 0.886 ± 0.076 | 0.881 ± 0.076 | 0.35 |
| 10000 (20%) | Q5 | 14.58 ± 0.73 | 0.865 ± 0.077 | 0.847 ± 0.076 | 0.03 |
<!-- /table -->

### Table 11: how much unlearning changes the same images (10% forget set)
For the same images, we measure the relative change in the 32-dimensional code and the squared change in reconstruction from the original model. The code shifts equally across all three groups, and the output shift is only slightly larger on forgotten images. The separately retrained model’s latent coordinates are unaligned with the original, so its latent shift gives only a rough sense of scale.
<!-- table:table11_latent_shift -->
| Model (vs original) | Latent shift, retained (%) | Latent shift, forgotten (%) | Latent shift, unseen (%) | Output shift ‖Δf‖², retained | Output shift ‖Δf‖², forgotten | Output shift ‖Δf‖², unseen |
|---|---|---|---|---|---|---|
| Unlearned | 3.0 ± 0.4 | 3.0 ± 0.4 | 3.0 ± 0.4 | 0.651 ± 0.125 | 0.702 ± 0.150 | 0.648 ± 0.123 |
| Retrained | 42.0 ± 9.3 | 41.9 ± 9.2 | 41.8 ± 9.1 | 2.330 ± 0.229 | 2.525 ± 0.230 | 2.602 ± 0.239 |
<!-- /table -->

### Figures

**Figure 1.** The original, retrained and unlearned models reconstruct the same retained, forgotten and unseen images (seed 1, 10% deletion). Each number is the reconstruction MSE multiplied by 10³.
![Figure 1](figures/fig1_reconstructions.png)

**Figure 2.** The left panel shows forget-set MSE relative to retraining with the same seed. The right panel shows attack AUC. Bands span one standard deviation across seeds 1–5. The dotted line shows the post-hoc run with steps proportional to forget-set size.
![Figure 2](figures/fig2_forgetting_curves.png)

**Figure 3.** Retained-image MSE against forget-set attack AUC across the strength sweep.
![Figure 3](figures/fig3_tradeoff_frontier.png)

**Figure 4.** Attack ROC curves for the forget set against test images (seed 1, 10% forget set).
![Figure 4](figures/fig4_mia_roc.png)

**Figure 5.** Per-image MSE (top) and latent norm (bottom) for forgotten and test images under each model (seed 1, 10% deletion). Vertical lines mark medians.
![Figure 5](figures/fig5_mse_histograms.png)

**Figure 6.** Test MSE for each digit after removing every training image of the digit 3.
![Figure 6](figures/fig6_class_level.png)

**Figure 7.** Randomly selected forgotten images appear on the left. The ones that changed most appear on the right (seed 1, 10% deletion). Each group includes original reconstructions with matched-MSE noise and maps showing where the pixels changed.
![Figure 7](figures/fig7_erasure_vs_noise.png)

**Figure 8.** The per-seed values behind Figure 2.
![Figure 8](figures/fig8_per_seed.png)

## Prior work and our contribution

Kurmanji et al. (2023) used NegGrad+ as a baseline for unlearning. We adapted its weighted ascent and descent objective to an unlabelled reconstruction task and capped each image’s ascent term at τ. Our evaluation draws on membership inference from Shokri et al. (2017) and exact retraining as a reference, as discussed by Bourtoule et al. (2021). We checked for leakage before unlearning, measured variation between retrains, counted over-forgetting as failure and compared changes with noise at the same MSE. The results describe the attacks we tested and provide no formal privacy guarantee.

## Notes and deviations

- **Initial leakage.** We set the brief’s requirement of AUC “clearly above 0.5” at 0.55 in `configs/default.json`. That made the starting signal large enough for an untouched model to fail the ±0.02 criterion. Seed 0 reached 0.557 (`results/leakage.json`), so we had no need for longer training, a smaller training set or canary images.
- **Test error.** The original model’s test MSE was 0.0070, slightly below the brief’s estimate of 0.01–0.02. Figure 1 shows the corresponding reconstructions.
- **Bottleneck activation.** We use ReLU in every hidden layer, including the 32-dimensional code, as specified in the brief.
- **Original model.** For each seed, one model trains on all 50,000 images and serves as the starting point at all four deletion sizes.
- **Second retrain.** Seed *s* + 100 controls the initial weights and batch order for the seed reference. It uses the same retained images as the exact baseline.
- **Partial batches.** We drop the last incomplete batch in each epoch. Reshuffling each epoch changes which images it contains.
- **Timing.** We measured elapsed time after JIT compilation in one process on an Apple M5 CPU. Each speedup uses exact retraining at the same deletion size as its baseline.
- **Digit-3 comparison.** The class-level attack uses all 1,010 test 3s as non-members. Comparing the same digit avoids differences in difficulty across digits.
- **Retrained attack AUC.** Test-file images were slightly easier for the retrained model to reconstruct than images from the training file. We therefore use its observed AUC of about 0.49 as our reference.
- **Follow-up analyses.** After seeing the seed 1–5 results, we added the scaled-step run, feature and difficulty analyses, and same-MSE noise comparison. We kept the original settings. Selecting the one passing 10% sweep setting (λ = 1, 500 steps, learning rate 3e-4) at that point would have used the test-set attack results for tuning.
