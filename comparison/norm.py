import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("metrics.csv")
df.columns = df.columns.str.strip()

# Modifica il nome se necessario
ERROR_COL = "norm_error"

df["n_qubits"] = pd.to_numeric(df["n_qubits"], errors="coerce")
df[ERROR_COL] = pd.to_numeric(df[ERROR_COL], errors="coerce")

df = df.dropna(subset=["n_qubits", ERROR_COL])
df = df[df[ERROR_COL] > 0]

# Massimo errore osservato per qubit e backend
summary = (
    df.groupby(["backend", "n_qubits"])[ERROR_COL]
      .max()
      .reset_index()
)

thresholds = [1e-10, 1e-6, 1e-3, 1e-2, 1e-1]

fig, ax = plt.subplots(figsize=(10, 6))

for backend, group in summary.groupby("backend"):
    group = group.sort_values("n_qubits")

    x = group["n_qubits"].to_numpy(dtype=float)
    y = group[ERROR_COL].to_numpy(dtype=float)

    ax.scatter(x, y, label=f"{backend}: dati")

    # Fit log10(error) = m*n + q
    if len(x) < 2:
        continue

    m, q = np.polyfit(x, np.log10(y), 1)

    x_fit = np.linspace(x.min(), 250, 500)
    y_fit = 10 ** (m * x_fit + q)

    ax.plot(x_fit, y_fit, label=f"{backend}: regressione")

    print(f"\n{backend}:")
    print(f"  log10(error) = {m:.5g} * n + {q:.5g}")

    if m > 0:
        for threshold in thresholds:
            n_cross = (np.log10(threshold) - q) / m
            print(
                f"  Soglia {threshold:.0e}: "
                f"n stimato = {n_cross:.2f}"
            )
    else:
        print("  L'errore non mostra una crescita esponenziale positiva.")

for threshold in thresholds:
    ax.axhline(
        threshold,
        linestyle="--",
        linewidth=0.8
    )

ax.set_yscale("log")
ax.set_xlabel("Numero di qubit")
ax.set_ylabel("Errore assoluto sulla norma")
ax.set_title("Errore di normalizzazione della QFT")
ax.grid(True, which="both", linestyle=":", alpha=0.4)
ax.legend(fontsize=8)
plt.tight_layout()
plt.show()