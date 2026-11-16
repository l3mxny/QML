"""
IonQ simulator sweep of the 0/1 depth sweep (hardware feasibility check).

Runs the generator circuits of each trained 0/1 model (depths (2,1), (2,2), (4,1), (8,2), seeds 42/43) and of the
ten-digit (8,2) baseline on the IonQ cloud simulator, for every combination of noise model and shot count, and compares
the estimated output distribution with the exact (noise-free) one of the simulated generator.

Per generated image it records
    fidelity        classical fidelity of the estimated and the exact output distribution (1 = identical)
    pixel_mae       mean absolute pixel difference of the decoded noisy image and the decoded exact image
    digit_exact     digit (0/1) a classifier trained on real 0/1 data assigns to the exact image (0/1 models only)
    digit_noisy     the same for the noisy image, i.e., digit_noisy == digit_exact means the digit survived the noise

Only the IonQ cloud simulator is used, never a QPU. Results are appended to ionq_results/ionq_01_sweep/sweep.csv after
every job, and combinations already in that file are skipped, so the sweep can be resumed. Raw counts are saved to
ionq_results/ionq_01_sweep/raw/. Needs IONQ_API_KEY in the environment or in apps/logistics/.env.

Run from apps/logistics:
    python ../../run_scripts/analysis/ionq_01/run_sweep.py
    python ../../run_scripts/analysis/ionq_01/run_sweep.py --depths="(2, 1)" --shots="(100, 1000)" --noise_models=ideal
"""

import contextlib
import io
import json
import os
import sys
import warnings

import numpy as np
import pandas as pd
from fire import Fire

HERE = os.path.dirname(os.path.abspath(__file__))
LOGISTICS = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(HERE))), "apps", "logistics")

from qugen.main.generator.continuous_qgan_model_handler import ContinuousQGANModelHandler  # noqa: E402
from qugen.main.hardware import ionq, qiskit_export  # noqa: E402

# (run name, depth, seed, digits) of the 0/1 depth sweep (experiments_configs/runs_01_depth_sweep.csv) and the
# ten-digit (8,2) baseline (experiments_configs/runs_small_circuits.csv)
RUNS = [
    ("continuous_mnist_0_1_4x4_N_12665_area_minmax_qgan_50c39fb5", "(2, 1)", 42, "0/1"),
    ("continuous_mnist_0_1_4x4_N_12665_area_minmax_qgan_020d75eb", "(2, 1)", 43, "0/1"),
    ("continuous_mnist_0_1_4x4_N_12665_area_minmax_qgan_5e4c9d77", "(2, 2)", 42, "0/1"),
    ("continuous_mnist_0_1_4x4_N_12665_area_minmax_qgan_ef177f1a", "(2, 2)", 43, "0/1"),
    ("continuous_mnist_0_1_4x4_N_12665_area_minmax_qgan_ffc91d44", "(4, 1)", 42, "0/1"),
    ("continuous_mnist_0_1_4x4_N_12665_area_minmax_qgan_15287afa", "(4, 1)", 43, "0/1"),
    ("continuous_mnist_0_1_4x4_N_12665_area_minmax_qgan_b6c11749", "(8, 2)", 42, "0/1"),
    ("continuous_mnist_0_1_4x4_N_12665_area_minmax_qgan_2335ab44", "(8, 2)", 43, "0/1"),
    ("continuous_mnist_0_1_2_3_4_5_6_7_8_9_4x4_N_60000_area_minmax_qgan_6538ebe1", "(8, 2)", None, "0-9"),
]
DATA_SET = "mnist_0_1_4x4_N_12665_area"


def digit_classifier():
    """0-vs-1 classifier trained on real data, as in run_scripts/analysis/plot_generation_01/collect_run.py."""
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.model_selection import train_test_split
    from sklearn.neural_network import MLPClassifier

    warnings.simplefilter("ignore", ConvergenceWarning)
    data = np.load(os.path.join(LOGISTICS, "training_data", f"{DATA_SET}.npy")) / 255.
    labels = np.load(os.path.join(LOGISTICS, "training_data", f"{DATA_SET}_labels.npy")).astype(int)
    x_train, x_test, y_train, y_test = train_test_split(data, labels, test_size=0.3, random_state=0, stratify=labels)
    clf = MLPClassifier(hidden_layer_sizes=(64,), early_stopping=True, max_iter=300, random_state=0).fit(x_train, y_train)
    print(f"Digit classifier accuracy on real test data: {clf.score(x_test, y_test):.4f}")
    return clf


def _as_tuple(value, cast=str):
    if isinstance(value, (list, tuple)):
        return tuple(cast(v) for v in value)
    return (cast(value),)


def _depths(value):
    """Depths as strings like '(2, 1)'. Fire parses --depths="(2, 1)" into the tuple (2, 1), i.e., a single depth."""
    if isinstance(value, (list, tuple)) and all(isinstance(v, int) for v in value):
        value = [tuple(value)]
    elif not isinstance(value, (list, tuple)):
        value = [value]
    return tuple(str(tuple(v)) if isinstance(v, (list, tuple)) else str(v) for v in value)


def main(depths=("(2, 1)", "(2, 2)", "(4, 1)", "(8, 2)"), shots=(100, 1000, 10000), noise_models=("ideal", "aria-1"),
         epoch=10000, n_samples=16, seed=0, smoothing=0.5, baseline=True, out_dir="ionq_results/ionq_01_sweep"):
    from dotenv import find_dotenv, load_dotenv
    load_dotenv(find_dotenv(usecwd=True))  # see sample_on_ionq.py: qiskit-ionq does not look in the working directory

    depths, noise_models, shots = _depths(depths), _as_tuple(noise_models), _as_tuple(shots, int)
    print(f"Depths {depths}, noise models {noise_models}, shots {shots}, epoch {epoch}, {n_samples} images per job")
    os.makedirs(os.path.join(out_dir, "raw"), exist_ok=True)
    csv_path = os.path.join(out_dir, "sweep.csv")
    done = set()
    if os.path.exists(csv_path):
        prev = pd.read_csv(csv_path)
        done = set(zip(prev["run"], prev["noise_model"], prev["shots"], prev["epoch"]))

    clf = digit_classifier()
    runs = [r for r in RUNS if r[1] in depths and (r[3] == "0/1" or baseline)]
    for name, depth, train_seed, digits in runs:
        todo = [(nm, s) for nm in noise_models for s in shots if (name, nm, s, epoch) not in done]
        if not todo:
            continue
        model = ContinuousQGANModelHandler()
        with contextlib.redirect_stdout(io.StringIO()):
            model.reload(model_name=name, epoch=epoch)
        n_qubits = model.n_qubits + model.n_ancilla_qubits
        noise = qiskit_export.sample_noise(model, n_samples, seed=seed)
        circuits = qiskit_export.generator_circuits(model, noise)
        exact_probs = qiskit_export.ideal_probs(model, noise)
        exact_images = qiskit_export.decode_probs(model, exact_probs).reshape(n_samples, -1)
        digit_exact = clf.predict(exact_images) if digits == "0/1" else np.full(n_samples, -1)
        np.savez(os.path.join(out_dir, "raw", f"{name}_epoch={epoch}_exact.npz"), exact_probs=exact_probs,
                 exact_images=exact_images)
        ops = circuits[0].count_ops()
        print(f"\n{name} depth {depth} seed {train_seed}: {n_qubits} qubits, {sum(ops.values())} ops, "
              f"{circuits[0].num_nonlocal_gates()} two-qubit gates per circuit")

        for noise_model, n_shots in todo:
            backend = ionq.get_backend("ionq_simulator", noise_model=noise_model)
            counts, job_id = ionq.run_circuits(circuits, backend, shots=n_shots, seed=seed,
                                               job_tags=["qgan", "ionq_01_sweep", noise_model])
            with open(os.path.join(out_dir, "raw", f"{name}_epoch={epoch}_{noise_model}_shots={n_shots}.json"), "w") as f:
                json.dump(dict(job_id=job_id, counts=counts), f)

            estimated = np.stack([qiskit_export.counts_to_probs(c, n_qubits) for c in counts])
            smoothed = np.stack([qiskit_export.counts_to_probs(c, n_qubits, smoothing=smoothing) for c in counts])
            images = qiskit_export.decode_probs(model, smoothed).reshape(n_samples, -1)
            fidelity = qiskit_export.classical_fidelity(estimated, exact_probs)
            digit_noisy = clf.predict(images) if digits == "0/1" else np.full(n_samples, -1)

            rows = pd.DataFrame(dict(
                run=name, digits=digits, depth=depth, train_seed=train_seed, epoch=epoch, noise_model=noise_model,
                shots=n_shots, sample=np.arange(n_samples), fidelity=fidelity,
                pixel_mae=np.abs(images - exact_images).mean(1), digit_exact=digit_exact, digit_noisy=digit_noisy,
                n_ops=sum(ops.values()), two_qubit_gates=circuits[0].num_nonlocal_gates(), job_id=job_id))
            rows.to_csv(csv_path, mode="a", header=not os.path.exists(csv_path), index=False)
            survived = (digit_noisy == digit_exact).mean() if digits == "0/1" else float("nan")
            print(f"  {noise_model:7s} {n_shots:6d} shots: fidelity {fidelity.mean():.4f} "
                  f"(min {fidelity.min():.4f}), digit kept {survived:.2f}")


if __name__ == "__main__":
    Fire(main)
