import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# --- Configurazione ---
INPUT_FILE = "metrics.csv"

# Leggi i dati
df = pd.read_csv(INPUT_FILE)
df.columns = df.columns.str.strip()

# Individua la colonna dell'errore
possible_errors = [
    "max_error",
    "max_amplitude_error",
    "max_abs_error",
    "max_abs_diff",
    "max_error_amplitude",
]

error_col = next(
    (col for col in possible_errors if col in df.columns),
    None
)

if error_col is None:
    raise ValueError(
        f"Colonna dell'errore non trovata. Colonne disponibili: {list(df.columns)}"
    )

required = {"n_qubits", "backend", error_col}
if not required.issubset(df.columns):
    raise ValueError(f"Colonne richieste: {required}")

df["n_qubits"] = pd.to_numeric(df["n_qubits"], errors="coerce")
df[error_col] = pd.to_numeric(df[error_col], errors="coerce")

df = df.dropna(subset=["n_qubits", error_col])
df = df[(df[error_col] > 0) & (df["n_qubits"] >= 1)]

# Massimo errore osservato per numero di qubit e backend
summary = (
    df.groupby(["backend", "n_qubits"])[error_col]
    .max()
    .reset_index()
)

# Ampiezza teorica della QFT applicata a uno stato base:
# |a_k| = 1 / sqrt(2**n)
N = 50
all_n = np.linspace(0, N, N)
theoretical_amplitude = 2.0 ** (-all_n / 2.0)

plt.figure(figsize=(10, 6))

# Ampiezza teorica
plt.plot(
    all_n,
    theoretical_amplitude,
    "k--",
    linewidth=2,
    label="Ampiezza teorica |a| = 2^(-n/2)"
)

# Una curva per backend e regressione log-lineare
for backend, group in summary.groupby("backend"):
    group = group.sort_values("n_qubits")
    x = group["n_qubits"].to_numpy(dtype=float)
    y = group[error_col].to_numpy(dtype=float)

    plt.scatter(x, y, s=28, label=f"{backend}: errore osservato")

    # Regressione lineare: log10(errore) = m*n + q
    if len(x) >= 2:
        m, q = np.polyfit(x, np.log10(y), 1)
        x_fit = np.linspace(x.min(), N, 200)
        y_fit = 10 ** (m * x_fit + q)

        plt.plot(
            x_fit,
            y_fit,
            linewidth=1.5,
            label=f"{backend}: fit (pendenza={m:.3f})"
        )

        # Intersezione tra regressione dell'errore e ampiezza teorica:
        # m*n + q = -n/2 * log10(2)
        denominator = m + 0.5 * np.log10(2)

        if not np.isclose(denominator, 0):
            n_cross = -q / denominator
            if np.isfinite(n_cross):
                print(
                    f"{backend}: intersezione stimata a "
                    f"n ≈ {n_cross:.2f} qubit"
                )

plt.yscale("log")
plt.xlabel("Numero di qubit")
plt.ylabel("Modulo dell'errore / ampiezza")
plt.title("Errore numerico QFT e ampiezza teorica")
plt.grid(True, which="both", linestyle=":", alpha=0.5)
plt.legend(fontsize=8)
plt.tight_layout()
plt.show()