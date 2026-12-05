#include <iostream>
#include <string>
#include <vector>
#include <fstream>
#include <stdexcept>
#include <chrono>
#include <cstdlib>
#include <complex>
#include <random>
#include <iomanip>
#include <algorithm>
#include "Quantum_Register.h"

using namespace std;

int main() {
    try {

        random_device rd;
        mt19937 gen(rd());

        ofstream file("data/benchmark.csv");

        if (!file.is_open())
            throw runtime_error("Impossibile aprire i file di output");

        file << "n_qubits,n0,backend,run,time_s\n";

        const vector<string> methods = {"Sequential", "OpenMP", "CUDA"};
        const int repetitions = 30;

        for (const string& method : methods) {
            for (int n = 1; n < 25; ++n) {
                for (int run = 1; run <= repetitions; ++run) {
                
                    uniform_int_distribution<int> dist(0, (1 << n) - 1);

                    int n0 = dist(gen);

                    string n_str = to_string(n);
                    string n0_str = to_string(n0);

                    char* new_argv[] = {
                        const_cast<char*>("benchmark"),
                        n_str.data(),
                        n0_str.data()
                    };

                    Quantum_Register q(3, new_argv);

                    const auto start = chrono::steady_clock::now();

                    if (method == "Sequential")
                        q.QFT();
                    else if (method == "OpenMP")
                        q.QFT_OpenMP();
                    else
                        q.QFT_CUDA();

                    const auto end = chrono::steady_clock::now();
                    const chrono::duration<double> elapsed = end - start;

                    if(run>2){
                        file << n << ','
                            << n0 << ','
                            << method << ','
                            << run << ','
                            << setprecision(12)
                            << elapsed.count() << '\n';

                        cout << "n = " << n
                            << ", backend = " << method
                            << ", run = " << run
                            << ", tempo = " << elapsed.count() << " s\n";
                    }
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