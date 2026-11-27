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

Quantum_Register::Quantum_Register(int argc, char* argv[]) : n_max(30), n_qubits(0), state(0){
    
    if (argc==2)
        n_qubits = parse_pos(argv[1], "n (numero di qubits)");
    else
        throw invalid_argument("Sintassi invalida. Esempio d'uso:" + string(argv[0]) + "-n");
    if (n_qubits > n_max)
        throw out_of_range("Numero massimo di qubit nel registro raggiunti. Massimo n consigliato: " + n_max);
    
    state.resize(size_t{1} << n_qubits);
    state[0] = 1.0;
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

size_t Quantum_Register::Measure() const{

    static thread_local std::mt19937_64 rng(
        std::random_device{}()
    );

    std::uniform_real_distribution<double> dist(0.0, 1.0);
    const double r = dist(rng);

    double cumulative = 0.0;

    for (std::size_t i = 0; i < state.size(); ++i) {
        cumulative += std::norm(state[i]);

        if (r < cumulative) {
            return i;
        }
    }

    return state.size() - 1;
}