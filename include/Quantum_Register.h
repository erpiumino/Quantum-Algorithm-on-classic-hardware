#pragma once
#include <iostream>
#include <string>
#include <vector>
#include <complex>
#include <cstddef>
#include <stdexcept>

class Quantum_Register{

private:
    std::size_t n_max;
    std::size_t n_qubits;
    std::vector<std::complex<double>> state; //Psi
    size_t parse_pos(const std::string& argv, const std::string& type = "");

public:
    explicit Quantum_Register(int argc, char* argv[]); //Costruttore

    void Hadamard(std::size_t target);
    void Phase_Shift(std::size_t target, double phi);
    void Controlled_Phase_Shift(std::size_t control, std::size_t target, double phi);
    void SWAP(std::size_t q1, std::size_t q2);
    void QFT();

    size_t Measure() const;
    void   Print_State() const;
};