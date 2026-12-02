#include "Quantum_Register.h"
#include <iostream>
#include <string>
#include <vector>
#include <complex>
#include <stdexcept>
#include <omp.h>

using namespace std;

void Quantum_Register::Hadamard_OpenMP(size_t target) {

    if (target >= n_qubits)
        throw out_of_range("Indice del qubit non valido");

    const size_t mask = size_t{1} << target;
    const size_t block_size = mask << 1;
    const double inv_sqrt2 = 1.0 / sqrt(2.0);

    #pragma omp parallel for
    for (long long block = 0;
         block < static_cast<long long>(state.size());
         block += static_cast<long long>(block_size)) {

        for (size_t offset = 0; offset < mask; ++offset) {
            const size_t i = static_cast<size_t>(block) + offset;
            const size_t j = i + mask;

            const auto a = state[i];
            const auto b = state[j];

            state[i] = (a + b) * inv_sqrt2;
            state[j] = (a - b) * inv_sqrt2;
        }
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

void Quantum_Register::Phase_Shift_OpenMP(size_t target, double phi) {

    if (target >= n_qubits)
        throw out_of_range("Indice del qubit non valido");

    const size_t mask = size_t{1} << target;
    const complex<double> phase = exp(complex<double>(0.0, phi));

    #pragma omp parallel for
    for (long long i = 0; i < static_cast<long long>(state.size()); ++i) {
        if (static_cast<size_t>(i) & mask)
            state[static_cast<size_t>(i)] *= phase;
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

void Quantum_Register::Controlled_Phase_Shift_OpenMP(size_t control, size_t target, double phi) {
    
    if (control >= n_qubits || target >= n_qubits)
        throw out_of_range("Indice dei qubit non valido");
    if (control == target)
        throw invalid_argument("Control e target devono essere qubit diversi");

    const size_t target_mask = size_t{1} << target;
    const size_t control_mask = size_t{1} << control;
    const complex<double> phase = exp(complex<double>(0.0, phi));

    #pragma omp parallel for
    for (long long i = 0; i < static_cast<long long>(state.size()); ++i) {
        if ((static_cast<size_t>(i) & control_mask) && (static_cast<size_t>(i) & target_mask))
            state[static_cast<size_t>(i)] *= phase;
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

void Quantum_Register::SWAP_OpenMP(size_t q1, size_t q2) {

    if (q1 >= n_qubits || q2 >= n_qubits)
        throw out_of_range("Indice dei qubit non valido");

    if (q1 == q2)
        return;

    const size_t q1_mask = size_t{1} << q1;
    const size_t q2_mask = size_t{1} << q2;

    #pragma omp parallel for
    for (long long idx = 0;
         idx < static_cast<long long>(state.size());
         ++idx) {

        const size_t i = static_cast<size_t>(idx);

        const bool bit1 = i & q1_mask;
        const bool bit2 = i & q2_mask;

        if (bit1 != bit2) {
            const size_t j = i ^ q1_mask ^ q2_mask;

            if (i < j)
                swap(state[i], state[j]);
        }
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

void Quantum_Register::QFT_OpenMP() {
    const double pi = std::acos(-1.0);

    for (size_t j = n_qubits; j-- > 0;) {
        for (size_t k = j + 1; k < n_qubits; ++k) {
            const double phi = pi / (size_t{1} << (k - j));

            Controlled_Phase_Shift_OpenMP(k, j, phi);
        }

        Hadamard_OpenMP(j);
    }

    for (size_t j = 0; j < n_qubits / 2; ++j) {
        SWAP_OpenMP(j, n_qubits - 1 - j);
    }
}
