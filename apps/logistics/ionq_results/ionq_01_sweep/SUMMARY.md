# Hardware feasibility check: 0/1 QGANs on the IonQ simulator

Date: 2026-11-10. Code: `main` at 45c4542, plus the changes listed at the end (branch `feature/ionq-01-check`). Only the IonQ **cloud
simulator** was used. Nothing was submitted to a QPU.

## Setup

- **Models.** The 0/1 depth sweep (`experiments_configs/runs_01_depth_sweep.csv`): depths (2,1), (2,2), (4,1) and
  (8,2), training seeds 42 and 43, iteration 10000. For comparison, the ten-digit (8,2) baseline
  (`..._6538ebe1`), also at iteration 10000.
- **Jobs.** Each job runs 16 generator circuits (16 noise inputs, seed 0) for one combination of noise profile and shot
  count. Noise profiles: `ideal` (shot noise only) and `aria-1` at 100, 1000 and 10000 shots. The `forte-1` profile
  ran at 1000 and 10000 shots and was added because the QPU candidate is Forte. That is 72 jobs, 1152 images in total.
- **Fidelity.** The classical fidelity of the estimated output distribution (32 basis states) with the exact one,
  computed without smoothing.
- **Did the digit survive?** A 0-vs-1 MLP classifier trained on real 4x4 data (98.1% test accuracy, the same as in
  `plot_generation_01`) labels the exact image and the noisy image. Images are decoded from the counts with a smoothing
  pseudo-count of 0.01 per basis state; see note 1.
- **Pixel correlation.** The per-image Pearson correlation of the noisy and exact pixels. It measures whether the
  spatial pattern survives, independent of brightness.

The numbers below come from `summary.csv` (means over both seeds and all 16 images; ± is the standard deviation over
images).

## Results

| model | 2q gates | ideal, 100 shots | ideal, 1000 | aria-1, 10000 | forte-1, 10000 |
|---|---:|---:|---:|---:|---:|
| 0/1 (2,1) | 28 | 0.960 | 0.995 | **0.917 ± 0.009** | 0.901 ± 0.010 |
| 0/1 (2,2) | 48 | 0.958 | 0.994 | 0.864 ± 0.021 | 0.839 ± 0.028 |
| 0/1 (4,1) | 56 | 0.956 | 0.994 | 0.837 ± 0.019 | 0.810 ± 0.022 |
| 0/1 (8,2) | 192 | 0.935 | 0.994 | 0.668 ± 0.038 | 0.633 ± 0.043 |
| 0-9 (8,2) baseline | 192 | 0.947 | 0.994 | 0.615 ± 0.036 | 0.582 ± 0.037 |

The two-qubit gate counts are those of the exported circuit before IonQ compiles it into native gates. The native
counts were not checked.

| model | pixel corr., ideal 10000 | pixel corr., aria-1 10000 | digit kept, ideal 1000 / 10000 | noisy images called "1", aria-1 10000 | exact images called "1" |
|---|---:|---:|---:|---:|---:|
| 0/1 (2,1) | 0.84 | 0.40 | 0.41 / 0.84 | 0 of 32 | 24 of 32 |
| 0/1 (2,2) | 0.83 | 0.69 | 0.88 / 0.94 | 0 of 32 | 16 of 32 |
| 0/1 (4,1) | 0.93 | 0.62 | 0.84 / 1.00 | 0 of 32 | 25 of 32 |
| 0/1 (8,2) | 0.97 | 0.65 | 0.88 / 0.94 | 0 of 32 | 16 of 32 |

Figures: `fidelity_vs_shots.png`, `fidelity_vs_gates.png`, `digit_kept_vs_shots.png` and `images_noisy.png`.

### 1. Does lower depth improve fidelity under aria-1 noise? Yes, clearly.

The fidelity falls steadily with the two-qubit gate count. The infidelity (1 - F) drops from 0.33 at (8,2) to 0.08 at
(2,1), about 4x lower. At 1000 and 10000 shots both training seeds agree to within 0.04 at every depth (per-seed
numbers are in the `make_plots.py` output).

The 0/1 (8,2) model scores slightly higher than the ten-digit (8,2) baseline at the same gate count (0.668 vs 0.615).
That gap comes from different trained weights, noise dimension and decoder, not from the circuit size.

The simulator's `forte-1` profile is 0.016 to 0.035 **lower** than `aria-1` for every model (10000 shots). I did not look
into why. IonQ's noise profiles are approximations, so this says nothing definite about the real devices.

### 2. How many shots are needed?

- **For the fidelity, about 1000.** Without device noise, shot noise alone costs about 0.04 to 0.065 fidelity at 100
  shots and about 0.006 at 1000. With noise, the fidelity at 1000 shots is already at its plateau: 1000 and 10000
  shots differ by at most 0.01 for every model under aria-1 and forte-1.
- **For decoded images, more.** Even without device noise, the 0/1 label of the decoded image matches the exact image
  for only 41 to 88% of images at 1000 shots, and for 84 to 100% at 10000. Most pixels are dark, so the bright color
  states that carry the image are rarely observed.

### 3. Does two-digit decoding survive the noise? No, not at any depth or shot count tested.

With aria-1 or forte-1 noise at 1000 or 10000 shots, the classifier labels essentially every noisy image "0". The one
exceptions are (2,1) at 1000 shots, where 10 of 32 images are called "1" under aria-1 and 2 of 32 under forte-1. At
10000 shots it is 0 of 32 for every model and both profiles. So the "digit kept" share falls to
the share of exact images that are 0s (0.22 to 0.50). That is a constant guess, not decoding.

The mechanism is visible in `images_noisy.png`. Noise drives the FRQI color qubit toward a mixed state, so every
pixel brightens toward gray. Mean brightness rises from 0.10-0.12 (exact) to 0.21-0.29 (aria-1, 10000 shots) for the
0/1 models, and to 0.38 for the baseline. A thin "1" then looks like a gray blob, which the classifier calls "0".

Some of the spatial pattern does survive: the pixel correlation is 0.6-0.7 for (2,2), (4,1) and (8,2). But a
per-image contrast stretch (min-max rescaling to the exact range) does not restore the digit either (column
`digit_kept_stretch_s0.01`). The damage is more than a uniform loss of contrast.

The (2,1) model has the best fidelity but the weakest surviving pattern (correlation 0.40). Its exact images are the
faintest and least digit-like of the sweep (its C2ST AUC is 0.95-0.97 in `plots_01_depth_sweep/summary.csv`), so
there is little signal for the noise to preserve. **A high fidelity does not mean the images survived.** The fidelity
is dominated by the large probabilities of the dark (color = 0) states, while the image is encoded in the small
color = 1 probabilities, which are exactly what the noise inflates.

### Comparison with the earlier ten-digit result

The earlier result `ionq_results/fidelity_..._6538ebe1_epoch=5000_shots=1000.csv` (epoch 5000, 4 images) has mean
fidelity 0.576 under aria-1 and 0.991 for ideal. Rerunning the same model at epoch 10000 with the current code gives
0.619 ± 0.031 and 0.994 (1000 shots, 16 images). That is consistent within about 1.5 standard deviations; the epoch
and the noise inputs differ.

## QPU (qpu.forte-1): not submitted, recommendation

**Is it worthwhile?** Not as a test of whether digits survive. Both simulator noise profiles predict they do not, at
every depth. A QPU run would mainly check how well IonQ's noise model matches the real device. If the team lead wants
that data point, the smallest useful run is:

```
cd apps/logistics
python ../../run_scripts/sample_on_ionq.py --model_name=continuous_mnist_0_1_4x4_N_12665_area_minmax_qgan_5e4c9d77 --epoch=10000 --qpu=qpu.forte-1 --n_samples=4 --shots=1000 --confirm_qpu=True
```

That is depth (2,2), seed 42: 48 two-qubit gates, the best balance of fidelity and image structure, and well-trained
exact images (half 0s, half 1s). It uses 4 circuits x 1000 shots = 4000 shots. 1000 shots is enough for the fidelity
(see point 2). Without `--confirm_qpu=True` the script refuses before contacting IonQ (this was checked).

**Cost estimate (not verified for our account).** The code submits through IonQ's own cloud (`IonQProvider`), whose
QPU prices are not public, so I could not check the real cost. As a reference, AWS Braket's list price for IonQ Forte
is $0.30 per task plus $0.08 per shot. Counting each circuit as a task, that is 4 x $0.30 + 4000 x $0.08 ≈ **$321**.
The same run with all 16 circuits would cost about $1,285. Braket also requires at least 2,500 shots per task when
error mitigation is on, which would raise the 4-circuit run to about $800. Whether IonQ's own cloud applies error
mitigation, and at what minimum, was not checked. Prices are from the
[Amazon Braket pricing page](https://aws.amazon.com/braket/pricing/) as of 2026-11-10.

## Caveats

- These are simulated noise profiles, not hardware.
- 16 images and 2 training seeds per depth. The fidelity spreads are small, but the per-model "digit" numbers rest on
  16 to 32 images.
- **Note 1, decoding smoothing.** `sample_on_ionq.py` decodes images with a pseudo-count of 0.5 per basis state. At
  100 to 1000 shots that strongly brightens dark pixels, even without noise. For example, for (2,1) without noise the
  mean pixel error vs the exact image is 0.28 at 0.5 vs 0.22 at 0.01 (100 shots), and 0.16 vs 0.10 (1000 shots). `summary.csv` reports both smoothings (`_s0.5`, `_s0.01`). The conclusions above hold for both. The fidelity
  never uses smoothing.

## Files and how to reproduce

Run from `apps/logistics`:

```
python ../../run_scripts/analysis/ionq_01/run_sweep.py                                          # ideal + aria-1
python ../../run_scripts/analysis/ionq_01/run_sweep.py --noise_models=forte-1 --shots="(1000, 10000)"
python ../../run_scripts/analysis/ionq_01/make_plots.py
```

- `summary.csv`: aggregated table.
- `sweep.csv` (one row per image: fidelity, digits, job ID) and `raw/` (counts per job and the exact output per model)
  are run outputs and are not committed. `run_sweep.py` writes them again; `make_plots.py` needs both.

Code changes:

- `run_scripts/sample_on_ionq.py`: loads `.env` from the working directory, because qiskit-ionq only looks next to its
  own installed files. Also adds `--qpu` with a required `--confirm_qpu=True`.
- New `run_scripts/analysis/ionq_01/` (`run_sweep.py`, `make_plots.py`).
