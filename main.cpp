#include <iostream>
#include <string>
#include <vector>
#include <fstream>
#include <stdexcept>
#include <chrono>
#include <cstdlib>
#include <complex>
#include <iomanip>
#include <algorithm>
#include "Quantum_Register.h"

using namespace std;

int main() {
    try {
        ofstream file("benchmark.csv");
        ofstream states_file("benchmark_states.csv");

        if (!file.is_open() || !states_file.is_open())
            throw runtime_error("Impossibile aprire i file di output");

        file << "n_qubits,n0,backend,run,time_s\n";
        states_file << "n_qubits,n0,backend,run,index,real,imag\n";

        const vector<string> methods = {"s", "o", "c"};
        const int repetitions = 30;
        const int warmup_runs = 1;

        for (const string& method : methods) {
            for (int n = 1; n < 10; ++n) {
                const int n0 = 1;

                string n_str = to_string(n);
                string n0_str = to_string(n0);

                char* new_argv[] = {
                    const_cast<char*>("benchmark"),
                    n_str.data(),
                    n0_str.data()
                };

                Quantum_Register q_init(3, new_argv);

                if (method == "s")
                    q_init.QFT();
                else if (method == "o")
                    q_init.QFT_OpenMP();
                else if (method == "c")
                    q_init.QFT_CUDA();
                else
                    throw runtime_error("Backend sconosciuto: " + method);

                for (int run = 1; run <= repetitions; ++run) {
                    Quantum_Register q(3, new_argv);

                    const auto start = chrono::steady_clock::now();

                    if (method == "s")
                        q.QFT();
                    else if (method == "o")
                        q.QFT_OpenMP();
                    else
                        q.QFT_CUDA();

                    const auto end = chrono::steady_clock::now();
                    const chrono::duration<double> elapsed = end - start;

                    file << n << ','
                         << n0 << ','
                         << method << ','
                         << run << ','
                         << setprecision(12)
                         << elapsed.count() << '\n';

                    // Salvataggio delle ampiezze complesse.
                    const auto& state = q.get_state();

                    for (size_t i = 0; i < state.size(); ++i) {
                        states_file << n << ','
                                    << n0 << ','
                                    << method << ','
                                    << run << ','
                                    << i << ','
                                    << setprecision(17)
                                    << state[i].real() << ','
                                    << state[i].imag() << '\n';
                    }

                    cout << "n = " << n
                         << ", backend = " << method
                         << ", run = " << run
                         << ", tempo = " << elapsed.count() << " s\n";
                }
            }
        }
    }
    catch (const exception& error) {
        cerr << "Benchmark QFT: " << error.what() << '\n';
        return EXIT_FAILURE;
    }

    return EXIT_SUCCESS;
}