#include "Quantum_Register.h"
#include <iostream>
#include <string>
#include <vector>
#include <cmath>
#include <complex>
#include <cstddef>
#include <stdexcept>
#include <random>

using namespace std;

Quantum_Register::Quantum_Register(int argc, char* argv[]) : n_max(30), n_qubits(0), n_0(0), state(0), mode("Sequential") {

    if (argc<2 or argc>4)
        throw invalid_argument("Sintassi invalida. Esempio d'uso:" + string(argv[0]) + " n n0 mode\nLo stato iniziale n0 e la modalità sono opzionali\nValori standard: n0=0, mode=Sequential\nAltre modalità: OpenMP, Cuda");
    n_qubits = parse_pos(argv[1], "n (numero di qubits)");
    
    if (argc >= 3 && string(argv[2]) != "0")
        n_0 = parse_pos(argv[2], "n_0 (stato iniziale)");

    if (argc >= 4) {
        const string requested_mode = argv[3];

        if (requested_mode == "Sequential" || requested_mode == "sequential")
            mode = "s";
        else if (requested_mode == "OpenMP" || requested_mode == "Openmp" || requested_mode == "openmp")
            mode = "o";
        else if (requested_mode == "CUDA" || requested_mode == "Cuda" || requested_mode == "cuda")
            mode = "c";

        else
            throw invalid_argument("Modalità non riconosciuta: " + requested_mode);
    }

    if (n_qubits > n_max)
        throw out_of_range("Numero massimo di qubit nel registro raggiunti. Massimo n consigliato: " + to_string(n_max));
    
    const size_t dimensione = size_t{1} << n_qubits;

    if (n_0 >= dimensione)
        throw out_of_range("Stato iniziale fuori dal range massimo");
    
    state.resize(dimensione);
    state[n_0] = 1.0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

size_t Quantum_Register::parse_pos(const string& argv, const string& type) {
    size_t size = 0;
    int value;

    try {
        value = stoi(argv, &size);
    }
    catch (const exception&) {
        throw invalid_argument("L'opzione " + type + " richiede un intero positivo, ricevuto '" + argv + "' invece");
    }

    if (size != argv.size() || value <= 0) {
        throw invalid_argument("L'opzione " + type + " richiede un intero positivo, ricevuto '" + argv + "' invece");
    }

    return static_cast<size_t>(value);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

void Quantum_Register::Hadamard(size_t target){

    if (target >= n_qubits)
        throw out_of_range("Indice del qubit non valido");

    const size_t mask = size_t{1} << target;
    const size_t block_size = mask << 1;

    for (size_t block = 0; block < state.size();
         block += block_size) {

        for (size_t offset = 0; offset < mask; ++offset) {
            const size_t i = block + offset;
            const size_t j = i + mask;

            const auto a = state[i];
            const auto b = state[j];

            state[i] = (a + b) * 1.0 / sqrt(2.0);
            state[j] = (a - b) * 1.0 / sqrt(2.0);
        }
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

void Quantum_Register::Phase_Shift(size_t target, double phi) {

    if (target >= n_qubits)
        throw out_of_range("Indice del qubit non valido");

    const size_t mask = size_t{1} << target;
    const complex<double> phase = exp(complex<double>(0.0, phi));

    for (size_t i = 0; i < state.size(); ++i) {
        if (i & mask)
            state[i] *= phase;
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

void Quantum_Register::Controlled_Phase_Shift(size_t control, size_t target, double phi) {
    
    if (control >= n_qubits || target >= n_qubits)
        throw out_of_range("Indice dei qubit non valido");
    if (control == target)
        throw invalid_argument("Control e target devono essere qubit diversi");

    const size_t target_mask = size_t{1} << target;
    const size_t control_mask = size_t{1} << control;
    const complex<double> phase = exp(complex<double>(0.0, phi));

    for (size_t i = 0; i < state.size(); ++i) {
        if ((i & control_mask) && (i & target_mask))
            state[i] *= phase;
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

void Quantum_Register::SWAP(size_t q1, size_t q2) {

    if (q1 >= n_qubits || q2 >= n_qubits)
        throw out_of_range("Indice dei qubit non valido");
    if (q1==q2)
        return;
    
    const size_t q1_mask = size_t{1} << q1;
    const size_t q2_mask = size_t{1} << q2;

    for (size_t i = 0; i < state.size(); ++i) {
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

void Quantum_Register::QFT() {
    const double pi = std::acos(-1.0);

    for (size_t j = n_qubits; j-- > 0;) {
        for (size_t k = j + 1; k < n_qubits; ++k) {
            const double phi = pi / (size_t{1} << (k - j));

            Controlled_Phase_Shift(k, j, phi);
        }

        Hadamard(j);
    }

    for (size_t j = 0; j < n_qubits / 2; ++j) {
        SWAP(j, n_qubits - 1 - j);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

size_t Quantum_Register::Measure() const{

    static thread_local mt19937_64 rng(
        random_device{}()
    );

    uniform_real_distribution<double> dist(0.0, 1.0);
    const double r = dist(rng);

    double cumulative = 0.0;

    for (size_t i = 0; i < state.size(); ++i) {
        cumulative += norm(state[i]);

        if (r < cumulative) {
            return i;
        }
    }

    return state.size() - 1;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

void Quantum_Register::Print_State() const {
    for (size_t i = 0; i < state.size(); ++i) {
        cout << i << ": " << state[i] << '\n';
    }
}