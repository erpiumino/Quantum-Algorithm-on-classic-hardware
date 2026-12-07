import csv
from collections import defaultdict

import numpy as np
import matplotlib.pyplot as plt


# ============================================================
# CONFIGURAZIONE
# ============================================================

INPUT_FILE = "/home/erpiumino/Scrivania/benchmark_states_tmp.csv"

BACKENDS = ["Sequential", "OpenMP", "CUDA"]


# ============================================================
# QFT TEORICA
# ============================================================

def theoretical_qft(n_qubits, n0):
    """
    QFT teorica dello stato computazionale |n0>,
    con convenzione di fase positiva.
    """
    dim = 1 << n_qubits
    k = np.arange(dim)

    return np.exp(2j * np.pi * n0 * k / dim) / np.sqrt(dim)


# ============================================================
# METRICHE
# ============================================================

def calculate_metrics(computed, theoretical):
    difference = computed - theoretical
    abs_error = np.abs(difference)

    norm = np.linalg.norm(computed)
    fidelity = abs(np.vdot(theoretical, computed)) ** 2

    return {
        "max_abs_error": np.max(abs_error),
        "mean_abs_error": np.mean(abs_error),
        "rmse": np.sqrt(np.mean(abs_error**2)),
        "norm": norm,
        "norm_error": abs(norm - 1.0),
        "fidelity": fidelity,
    }


def compare_states(state_a, state_b):
    difference = np.abs(state_a - state_b)

    return {
        "max_abs_difference": np.max(difference),
        "rmse_difference": np.sqrt(np.mean(difference**2)),
    }


# ============================================================
# LETTURA E ANALISI DEL CSV
# ============================================================

def analyze_csv():
    metrics_rows = []
    backend_differences = []

    # Conserviamo soltanto gli stati dello stesso (n_qubits, n0, run)
    # necessari per confrontare i backend.
    current_key = None
    current_states = {}

    current_backend = None
    real_values = []
    imag_values = []
    expected_index = 0

    def process_backend_state(key, backend, real, imag):
        if backend is None:
            return

        n_qubits, n0, run = key
        dim = 1 << n_qubits

        if len(real) != dim:
            raise ValueError(
                f"Stato incompleto: n={n_qubits}, n0={n0}, "
                f"backend={backend}, run={run}. "
                f"Trovate {len(real)} ampiezze, attese {dim}."
            )

        computed = np.asarray(real) + 1j * np.asarray(imag)
        theoretical = theoretical_qft(n_qubits, n0)

        metrics = calculate_metrics(computed, theoretical)

        metrics_rows.append({
            "n_qubits": n_qubits,
            "n0": n0,
            "backend": backend,
            "run": run,
            "dimension": dim,
            **metrics,
        })

        current_states[backend] = computed

    def process_group(key, states):
        if key is None:
            return

        available = [
            backend for backend in BACKENDS
            if backend in states
        ]

        if len(available) < 2:
            return

        reference_backend = available[0]
        reference_state = states[reference_backend]

        for backend in available[1:]:
            result = compare_states(
                reference_state,
                states[backend]
            )

            backend_differences.append({
                "n_qubits": key[0],
                "n0": key[1],
                "run": key[2],
                "backend_a": reference_backend,
                "backend_b": backend,
                **result,
            })

    with open(INPUT_FILE, "r", newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)

        if reader.fieldnames is None:
            raise ValueError("Il CSV è vuoto.")

        # Accetta entrambe le possibili intestazioni.
        if "_qubits" in reader.fieldnames:
            qubits_column = "_qubits"
        elif "n_qubits" in reader.fieldnames:
            qubits_column = "n_qubits"
        else:
            raise ValueError(
                f"Colonna dei qubit non trovata: {reader.fieldnames}"
            )

        required = {
            "n0", "backend", "run", "index", "real", "imag"
        }

        missing = required - set(reader.fieldnames)
        if missing:
            raise ValueError(f"Colonne mancanti: {missing}")

        skipped_rows = 0

        for row in reader:
            try:
                # Ignora righe con campi mancanti o extra.
                if None in row or any(
                    row.get(col) is None or row.get(col) == ""
                    for col in reader.fieldnames
                ):
                    skipped_rows += 1
                    continue

                key = (
                    int(row[qubits_column]),
                    int(row["n0"]),
                    int(row["run"]),
                )
                backend = row["backend"]
                index = int(row["index"])
                real = float(row["real"])
                imag = float(row["imag"])

            except (ValueError, TypeError, KeyError):
                skipped_rows += 1
                continue

            # Quando cambia stato iniziale/run, chiude il gruppo.
            if key != current_key:
                process_backend_state(
                    current_key,
                    current_backend,
                    real_values,
                    imag_values,
                )
                process_group(current_key, current_states)

                current_key = key
                current_states = {}
                current_backend = None
                real_values = []
                imag_values = []
                expected_index = 0

            # Quando cambia backend, chiude lo stato precedente.
            if backend != current_backend:
                process_backend_state(
                    current_key,
                    current_backend,
                    real_values,
                    imag_values,
                )

                current_backend = backend
                real_values = []
                imag_values = []
                expected_index = 0

            # Salta indici inattesi senza interrompere l'analisi.
            if index != expected_index:
                skipped_rows += 1
                continue

            real_values.append(real)
            imag_values.append(imag)
            expected_index += 1

        print(f"Righe malformate o ignorate: {skipped_rows}")

        # Elabora l'ultimo stato e l'ultimo gruppo.
        process_backend_state(
            current_key,
            current_backend,
            real_values,
            imag_values,
        )
        process_group(current_key, current_states)

    return metrics_rows, backend_differences


# ============================================================
# SALVATAGGIO CSV
# ============================================================

def save_csv(rows, filename):
    if not rows:
        print(f"Nessun dato da salvare in {filename}")
        return

    with open(filename, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"Salvato: {filename}")


# ============================================================
# GRAFICI
# ============================================================

def plot_metric(metrics_rows, metric, ylabel, filename):
    values = defaultdict(list)

    for row in metrics_rows:
        values[(row["backend"], row["n_qubits"])].append(row[metric])

    fig, ax = plt.subplots(figsize=(9, 6))

    for backend in BACKENDS:
        ns = sorted(
            n for b, n in values
            if b == backend
        )

        if not ns:
            continue

        means = [
            np.mean(values[(backend, n)])
            for n in ns
        ]

        ax.plot(ns, means, marker="o", label=backend)

    ax.set_xlabel("Numero di qubit")
    ax.set_ylabel(ylabel)
    ax.set_title(ylabel + " in funzione del numero di qubit")
    ax.grid(True, alpha=0.3)
    ax.legend()

    if metric in {"max_abs_error", "mean_abs_error", "rmse"}:
        ax.set_yscale("log")

    fig.tight_layout()
    fig.savefig(filename, dpi=200)
    plt.show()
    plt.close(fig)


def plot_backend_differences(rows):
    values = defaultdict(list)

    for row in rows:
        pair = (
            row["backend_a"],
            row["backend_b"],
            row["n_qubits"],
        )
        values[pair].append(row["max_abs_difference"])

    fig, ax = plt.subplots(figsize=(9, 6))

    pairs = sorted({
        (row["backend_a"], row["backend_b"])
        for row in rows
    })

    for backend_a, backend_b in pairs:
        ns = sorted(
            n for a, b, n in values
            if a == backend_a and b == backend_b
        )

        if not ns:
            continue

        means = [
            np.mean(values[(backend_a, backend_b, n)])
            for n in ns
        ]

        ax.plot(
            ns,
            means,
            marker="o",
            label=f"{backend_a} vs {backend_b}",
        )

    ax.set_xlabel("Numero di qubit")
    ax.set_ylabel("Differenza massima assoluta")
    ax.set_title("Differenze numeriche tra backend")
    ax.set_yscale("log")
    ax.grid(True, alpha=0.3)
    ax.legend()

    fig.tight_layout()
    fig.savefig("backend_differences.png", dpi=200)
    plt.show()
    plt.close(fig)


# ============================================================
# MAIN
# ============================================================

def main():
    print(f"Lettura di {INPUT_FILE}...")

    metrics, differences = analyze_csv()

    print(f"Stati analizzati: {len(metrics)}")
    print(f"Confronti tra backend: {len(differences)}")

    save_csv(metrics, "metrics.csv")
    save_csv(differences, "backend_comparison.csv")

    plot_metric(
        metrics,
        "max_abs_error",
        "Errore massimo assoluto",
        "max_abs_error.png",
    )

    plot_metric(
        metrics,
        "rmse",
        "RMSE",
        "rmse.png",
    )

    plot_metric(
        metrics,
        "norm_error",
        "Errore sulla norma",
        "norm_error.png",
    )

    plot_backend_differences(differences)

    print("Analisi completata.")


if __name__ == "__main__":
    main()