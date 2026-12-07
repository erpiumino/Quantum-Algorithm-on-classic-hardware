#include <iostream>
#include <string>
#include <vector>
#include <fstream>
#include <stdexcept>
#include <cstdlib>
#include <complex>
#include <random>
#include <iomanip>
#include <algorithm>
#include <cstdint>

#include "Quantum_Register.h"

using namespace std;

int main() {
    try {
        constexpr int exhaustive_max = 10;
        constexpr int sampled_max = 20;
        constexpr int samples_per_n = 10;
        constexpr int seed = 12345;

        mt19937 gen(seed);

        ofstream file("data/benchmark_states.csv");
        if (!file.is_open()) {
            throw runtime_error("Impossibile aprire data/benchmark_states.csv");
        }

        file << "n_qubits,n0,backend,run,index,real,imag\n";
        file << setprecision(17);

        const vector<string> methods = {
            "Sequential",
            "OpenMP",
            "CUDA"
        };

        // Una sola esecuzione per ogni stato iniziale e backend.
        constexpr int run = 1;

        for (int n = 1; n <= sampled_max; ++n) {
            vector<size_t> initial_states;

            if (n <= exhaustive_max) {
                // Test esaustivo: tutti gli stati computazionali di base.
                const size_t dimension = size_t{1} << n;

                initial_states.resize(dimension);

                for (size_t n0 = 0; n0 < dimension; ++n0) {
                    initial_states[n0] = n0;
                }
            } else {
                // Test campionato: 10 stati iniziali distinti.
                const size_t dimension = size_t{1} << n;

                uniform_int_distribution<size_t> dist(
                    0, dimension - 1
                );

                initial_states.reserve(samples_per_n);

                while (initial_states.size() < samples_per_n) {
                    const size_t n0 = dist(gen);

                    if (find(
                            initial_states.begin(),
                            initial_states.end(),
                            n0
                        ) == initial_states.end()) {
                        initial_states.push_back(n0);
                    }
                }

                sort(initial_states.begin(), initial_states.end());
            }

            cout << "\n=== n = " << n
                 << " qubit, stati iniziali = "
                 << initial_states.size() << " ===\n";

            for (const string& method : methods) {
                for (size_t n0 : initial_states) {
                    const string n_str = to_string(n);
                    const string n0_str = to_string(n0);

                    char* new_argv[] = {
                        const_cast<char*>("benchmark_states"),
                        const_cast<char*>(n_str.c_str()),
                        const_cast<char*>(n0_str.c_str())
                    };

                    // Costruzione del registro nello stato |n0>.
                    Quantum_Register q(3, new_argv);

                    // Esecuzione della QFT.
                    if (method == "Sequential") {
                        q.QFT();
                    } else if (method == "OpenMP") {
                        q.QFT_OpenMP();
                    } else if (method == "CUDA") {
                        q.QFT_CUDA();
                    }

                    // Recupera tutte le ampiezze dello stato finale.
                    const auto& state = q.get_state();

                    // Salva una riga per ogni ampiezza complessa.
                    for (size_t i = 0; i < state.size(); ++i) {
                        file << n << ','
                             << n0 << ','
                             << method << ','
                             << run << ','
                             << i << ','
                             << state[i].real() << ','
                             << state[i].imag() << '\n';
                    }

                    if (!file) {
                        throw runtime_error(
                            "Errore durante la scrittura del CSV"
                        );
                    }

                    cout << "n=" << n
                         << ", backend=" << method
                         << ", n0=" << n0
                         << ", stato salvato ("
                         << state.size() << " ampiezze)\n";
                }
            }

            // Assicura che i risultati siano scritti su disco
            // anche durante le simulazioni più lunghe.
            file.flush();

            if (!file) {
                throw runtime_error(
                    "Errore durante il flush del file CSV"
                );
            }
        }

        cout << "\nValidazione completata.\n"
             << "Risultati salvati in data/benchmark_states.csv\n";

    } catch (const exception& error) {
        cerr << "Benchmark states: " << error.what() << '\n';
        return EXIT_FAILURE;
    }

    return EXIT_SUCCESS;
}