"""
Summary table and figures of the IonQ simulator sweep (run_sweep.py).

Reads ionq_results/ionq_01_sweep/sweep.csv and the raw counts in ionq_results/ionq_01_sweep/raw/, decodes the images
again with two smoothing pseudo-counts per basis state (0.5, the default of sample_on_ionq.py, and 0.01, which biases
dark pixels much less at low shot counts) and writes to ionq_results/ionq_01_sweep/:
    summary.csv                 one row per model group (digits, depth), noise model and shot count
    fidelity_vs_shots.png       fidelity with the exact output vs shots, per depth, one panel per noise model
    fidelity_vs_gates.png       noisy fidelity vs two-qubit gates per circuit, at the largest shot count
    digit_kept_vs_shots.png     pixel correlation with the exact image and share of 0/1 images whose digit survives
    images_noisy.png            exact vs noisy images (seed 42 models and the ten-digit baseline)

Run from apps/logistics:
    python ../../run_scripts/analysis/ionq_01/make_plots.py
"""

import contextlib
import io
import json
import os
import sys

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_sweep import digit_classifier  # noqa: E402

from qugen.main.generator.continuous_qgan_model_handler import ContinuousQGANModelHandler  # noqa: E402
from qugen.main.hardware import qiskit_export  # noqa: E402

OUT = "ionq_results/ionq_01_sweep"
SMOOTHINGS = (0.5, 0.01)
OLD_BASELINE = ("ionq_results/fidelity_continuous_mnist_0_1_2_3_4_5_6_7_8_9_4x4_N_60000_area_minmax_qgan_6538ebe1"
                "_epoch=5000_shots=1000.csv")
DEPTHS = ["(2, 1)", "(2, 2)", "(4, 1)", "(8, 2)"]
COLORS = dict(zip(DEPTHS, ["#1f77b4", "#2ca02c", "#ff7f0e", "#d62728"]))
BASELINE_COLOR = "#555555"


def label(digits, depth):
    return f"0/1 {depth}" if digits == "0/1" else f"0-9 baseline {depth}"


sweep = pd.read_csv(f"{OUT}/sweep.csv")
sweep["train_seed"] = sweep["train_seed"].fillna(-1).astype(int)
clf = digit_classifier()

# Decode the images again from the raw counts with each smoothing
decoded, images = [], {}
for run, group in sweep.groupby("run", sort=False):
    model = ContinuousQGANModelHandler()
    with contextlib.redirect_stdout(io.StringIO()):
        model.reload(model_name=run, epoch=int(group["epoch"].iloc[0]))
    n_qubits = model.n_qubits + model.n_ancilla_qubits
    epoch = int(group["epoch"].iloc[0])
    exact = np.load(f"{OUT}/raw/{run}_epoch={epoch}_exact.npz")["exact_images"]
    images[(run, "exact")] = exact
    is01 = group["digits"].iloc[0] == "0/1"
    for (noise_model, shots), rows in group.groupby(["noise_model", "shots"], sort=False):
        with open(f"{OUT}/raw/{run}_epoch={epoch}_{noise_model}_shots={shots}.json") as f:
            counts = json.load(f)["counts"]
        out = rows[["run", "noise_model", "shots", "sample"]].copy()
        for s in SMOOTHINGS:
            probs = np.stack([qiskit_export.counts_to_probs(c, n_qubits, smoothing=s) for c in counts])
            img = qiskit_export.decode_probs(model, probs).reshape(len(counts), -1)
            images[(run, noise_model, shots, s)] = img
            out[f"pixel_mae_s{s}"] = np.abs(img - exact).mean(1)
            out[f"pearson_s{s}"] = [np.corrcoef(a, b)[0, 1] for a, b in zip(img, exact)]  # spatial pattern kept
            out[f"digit_kept_s{s}"] = (clf.predict(img) == clf.predict(exact)).astype(float) if is01 else np.nan
            # Per-image contrast stretch to the exact range: undoes a uniform brightening/contrast loss, if that is all
            # the noise does
            stretched = (img - img.min(1, keepdims=True)) / (np.ptp(img, 1, keepdims=True) + 1e-12) * exact.max()
            out[f"digit_kept_stretch_s{s}"] = (clf.predict(stretched) == clf.predict(exact)).astype(float) if is01 else np.nan
            out[f"noisy_says_1_s{s}"] = (clf.predict(img) == 1).astype(float) if is01 else np.nan
        out["exact_says_1"] = (clf.predict(exact) == 1).astype(float) if is01 else np.nan
        out["mean_brightness_noisy"] = images[(run, noise_model, shots, SMOOTHINGS[1])].mean(1)
        out["mean_brightness_exact"] = exact.mean(1)
        decoded.append(out)
sweep = sweep.merge(pd.concat(decoded), on=["run", "noise_model", "shots", "sample"])

# Summary over both training seeds and all images
agg = dict(fidelity_mean=("fidelity", "mean"), fidelity_std=("fidelity", "std"), fidelity_min=("fidelity", "min"),
           two_qubit_gates=("two_qubit_gates", "first"), n_images=("fidelity", "size"))
for s in SMOOTHINGS:
    for key in ["pixel_mae", "pearson", "digit_kept", "digit_kept_stretch", "noisy_says_1"]:
        agg[f"{key}_s{s}"] = (f"{key}_s{s}", "mean")
agg.update(exact_says_1=("exact_says_1", "mean"), mean_brightness_exact=("mean_brightness_exact", "mean"),
           mean_brightness_noisy=("mean_brightness_noisy", "mean"))
summary = (sweep.groupby(["digits", "depth", "noise_model", "shots"], sort=False).agg(**agg).reset_index()
           .sort_values(["digits", "two_qubit_gates", "noise_model", "shots"], ascending=[False, True, False, True]))
summary.round(4).to_csv(f"{OUT}/summary.csv", index=False)
print(summary.round(4).to_string(index=False))

per_seed = (sweep.groupby(["digits", "depth", "train_seed", "noise_model", "shots"])["fidelity"].mean().unstack("shots"))
print("\nMean fidelity per training seed:\n" + per_seed.round(4).to_string())

old = pd.read_csv(OLD_BASELINE) if os.path.exists(OLD_BASELINE) else None

NOISY = [nm for nm in ["aria-1", "forte-1"] if nm in set(summary["noise_model"])]
NOISE_LS = {"ideal": ":", "aria-1": "-", "forte-1": "--"}
max_shots = summary["shots"].max()

# Fidelity vs shots, one panel per noise model
panels = ["ideal"] + NOISY
fig, axes = plt.subplots(1, len(panels), figsize=(5.2 * len(panels), 4.2), sharey=True)
for ax, noise_model in zip(axes, panels):
    for (digits, depth), g in summary[summary["noise_model"] == noise_model].groupby(["digits", "depth"], sort=False):
        color = COLORS[depth] if digits == "0/1" else BASELINE_COLOR
        ls = "-" if digits == "0/1" else "--"
        ax.errorbar(g["shots"], g["fidelity_mean"], yerr=g["fidelity_std"], marker="o", ls=ls, color=color,
                    capsize=3, label=label(digits, depth))
    if old is not None and noise_model in set(old["noise_model"]):
        o = old[old["noise_model"] == noise_model]["fidelity"]
        ax.scatter([1000], [o.mean()], marker="x", s=70, color="black", zorder=5,
                   label="0-9 baseline, epoch 5000 (earlier run)")
    ax.set_xscale("log")
    ax.set_xlabel("shots per circuit")
    ax.set_title("IonQ simulator, " + ("noise-free (shot noise only)" if noise_model == "ideal"
                                       else f"{noise_model} noise"))
    ax.grid(alpha=0.3)
axes[0].set_ylabel("classical fidelity with exact output")
axes[0].legend(fontsize=8, loc="lower right")
fig.tight_layout()
fig.savefig(f"{OUT}/fidelity_vs_shots.png", dpi=200)
plt.close(fig)

# Noisy fidelity vs two-qubit gates, at the largest shot count
fig, ax = plt.subplots(figsize=(6.5, 4.4))
for noise_model, marker in zip(NOISY, ["o", "^"]):
    s = summary[(summary["noise_model"] == noise_model) & (summary["shots"] == max_shots)]
    for _, r in s.iterrows():
        color = COLORS[r["depth"]] if r["digits"] == "0/1" else BASELINE_COLOR
        ax.errorbar(r["two_qubit_gates"] + (0 if marker == "o" else 3), r["fidelity_mean"], yerr=r["fidelity_std"],
                    marker=marker if r["digits"] == "0/1" else "s", mfc=color if marker == "o" else "white",
                    color=color, capsize=3, ls="none", label=f"{label(r['digits'], r['depth'])}, {noise_model}")
ax.set_xlabel("two-qubit gates per generator circuit (exported, before IonQ compilation)")
ax.set_ylabel("classical fidelity with exact output")
ax.set_title(f"IonQ simulator noise models, {max_shots} shots")
ax.grid(alpha=0.3)
ax.legend(fontsize=7, ncol=2)
fig.tight_layout()
fig.savefig(f"{OUT}/fidelity_vs_gates.png", dpi=200)
plt.close(fig)

# Image structure and digit kept vs shots (decoded with the small smoothing)
sm = SMOOTHINGS[1]
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
panels = [(f"pearson_s{sm}", "pixel correlation of noisy and exact image", True),
          (f"digit_kept_s{sm}", "share of 0/1 images with the same digit as exact", False)]
for ax, (key, ylabel, with_baseline) in zip(axes, panels):
    for (digits, depth, noise_model), g in summary.groupby(["digits", "depth", "noise_model"], sort=False):
        if digits != "0/1" and not with_baseline:
            continue
        color = COLORS[depth] if digits == "0/1" else BASELINE_COLOR
        ax.plot(g["shots"], g[key], marker="o", color=color, ls=NOISE_LS[noise_model],
                label=f"{label(digits, depth)}, {noise_model}")
    ax.set_xscale("log")
    ax.set_xlabel("shots per circuit")
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.3)
axes[1].axhline(0.5, color="gray", lw=0.8)
axes[0].set_title(f"dotted: noise-free, solid: aria-1, dashed: forte-1 (smoothing {sm})", fontsize=9)
axes[1].set_title("with noise, (almost) all images are classified as 0", fontsize=9)
axes[0].legend(fontsize=5.5, ncol=2)
fig.tight_layout()
fig.savefig(f"{OUT}/digit_kept_vs_shots.png", dpi=200)
plt.close(fig)

# Images: exact vs each noise model at the largest shot count, seed 42 models and the baseline
show = [r for r in sweep.drop_duplicates("run").itertuples() if r.train_seed in (42, -1)]
n_col, n_rows = 6, 1 + len(NOISY)
fig, axes = plt.subplots(n_rows * len(show), n_col, figsize=(1.3 * n_col + 2.2, 1.35 * n_rows * len(show)),
                         squeeze=False)
for i, r in enumerate(show):
    keys = [((r.run, "exact"), "exact")] + [((r.run, nm, max_shots, sm), f"{nm} {max_shots}") for nm in NOISY]
    for j, (key, name) in enumerate(keys):
        row = n_rows * i + j
        for col in range(n_col):
            axes[row][col].imshow(np.clip(images[key][col].reshape(4, 4), 0, 1), cmap="gray", vmin=0, vmax=1)
            axes[row][col].set_xticks([])
            axes[row][col].set_yticks([])
        axes[row][0].set_ylabel(f"{label(r.digits, r.depth)}\n{name}", rotation=0, ha="right", va="center", fontsize=8)
fig.tight_layout()
fig.savefig(f"{OUT}/images_noisy.png", dpi=200)
plt.close(fig)
print(f"\nSaved summary and figures to {OUT}/")
