import numpy as np
from time import perf_counter

from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector
from qiskit.circuit.library import QFTGate


def QFT(n_qubits, n0):
    qc = QuantumCircuit(n_qubits)

    for q in range(n_qubits):
        if (n0 >> q) & 1:
            qc.x(q)

    qc.append(QFTGate(n_qubits), range(n_qubits))
    state = Statevector.from_instruction(qc)

    return state.data

########################################################################################################


def QFT_timed(n_qubits, n0):
    # Preparazione dello stato iniziale fuori dalla regione cronometrata.
    initial_state = np.zeros(1 << n_qubits, dtype=complex)
    initial_state[n0] = 1.0

    qc = QuantumCircuit(n_qubits)
    qc.append(QFTGate(n_qubits), range(n_qubits))

    state = Statevector(initial_state)

    start = perf_counter()
    result = state.evolve(qc)
    elapsed = perf_counter() - start

    return result.data, elapsed

########################################################################################################

def input_hand():
    try:
        n = int(input("Inserisci il numero di qubit del registro: "))
        n0 = int(input("Inserisci l'indice dello stato iniziale n0: "))
    except ValueError:
        raise ValueError("Devi inserire numeri interi validi.") from None

    if n < 1:
        raise ValueError("Il numero di qubit deve essere almeno 1.")

    if n >= 30:
        raise ValueError("Il numero di qubit deve essere inferiore a 30.")

    if not 0 <= n0 < (1 << n):
        raise ValueError(
            f"Per {n} qubit, n0 deve essere compreso "
            f"tra 0 e {(1 << n) - 1}."
        )

    return n, n0

########################################################################################################

if __name__ == "__main__":
    input_man = True

    if input_man:
        n, n0 = input_hand()
    else:
        n, n0 = 3, 1

    result = QFT(n, n0)

    for i, amplitude in enumerate(result):
        print(
            f"{i}: "
            f"({amplitude.real:.10g}, "
            f"{amplitude.imag:.10g})"
        )

    print("\nNorma:", np.sum(np.abs(result) ** 2))