import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("data/benchmark.csv")
df["time_s"] = pd.to_numeric(df["time_s"], errors="raise")
df = df[df["time_s"].notna() & (df["time_s"] > 0)].copy()

df1 = pd.read_csv("data/qiskit_benchmark.csv")
df1["time_s"] = pd.to_numeric(df1["time_s"], errors="raise")
df1 = df1[df1["time_s"].notna() & (df1["time_s"] > 0)].copy()

# Raggruppa per numero di qubit e backend, ignorando n0.
group_cols = ["n_qubits", "backend"]

def remove_outliers(group):
    q1 = group["time_s"].quantile(0.3)
    q3 = group["time_s"].quantile(0.7)
    iqr = q3 - q1
    return group[
        group["time_s"].between(
            q1 - 1.5 * iqr,
            q3 + 1.5 * iqr
        )
    ]

df = (
    df.groupby(group_cols, group_keys=False)
    .apply(remove_outliers)
    .reset_index(drop=True)
)
df1 = (
    df1.groupby(group_cols, group_keys=False)
    .apply(remove_outliers)
    .reset_index(drop=True)
)

summary = (
    df.groupby(group_cols)["time_s"]
    .agg(["mean", "std", "count"])
    .reset_index()
)

summary1 = (
    df1.groupby(group_cols)["time_s"]
    .agg(["mean", "std", "count"])
    .reset_index()
)

plt.figure(figsize=(10, 6))

for backend in sorted(summary["backend"].unique()):
    subset = (
        summary[summary["backend"] == backend]
        .sort_values("n_qubits")
    )

    plt.errorbar(
        subset["n_qubits"],
        subset["mean"],
        yerr=subset["std"].fillna(0),
        marker="o",
        capsize=3,
        label=backend
    )

for backend in sorted(summary1["backend"].unique()):
    subset = (
        summary1[summary1["backend"] == backend]
        .sort_values("n_qubits")
    )

    plt.errorbar(
        subset["n_qubits"],
        subset["mean"],
        yerr=subset["std"].fillna(0),
        marker="o",
        capsize=3,
        label=backend
    )

#plt.yscale("log")
plt.xlabel("Numero di qubit")
plt.ylabel("Tempo medio (s)")
plt.title("Benchmark QFT")
plt.grid(True, which="both", alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig("data/qiskit_benchmark.png", dpi=150)
plt.show()