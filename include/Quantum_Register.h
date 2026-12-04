#pragma once
#include <iostream>
#include <cstddef>
#include <complex>
#include <string>
#include <vector>
#include <stdexcept>

class Quantum_Register{

private:
    std::size_t n_max;
    std::size_t n_qubits;
    std::size_t n_0; //Stato iniziale
    std::vector<std::complex<double>> state; //Psi
    std::string mode; //Sequenziale o Parallelizzato
    size_t parse_pos(const std::string& argv, const std::string& type = "");

public:
    explicit Quantum_Register(int argc, char* argv[]); //Costruttore
    std::string get_mode() {return mode;};

    void Hadamard       (std::size_t target);
    void Hadamard_OpenMP(std::size_t target);
    void Hadamard_CUDA  (std::size_t target);

    void Phase_Shift        (std::size_t target, double phi);
    void Phase_Shift_OpenMP (std::size_t target, double phi);
    void Phase_Shift_CUDA   (std::size_t target, double phi);

    void Controlled_Phase_Shift         (std::size_t control, std::size_t target, double phi);
    void Controlled_Phase_Shift_OpenMP  (std::size_t control, std::size_t target, double phi);
    void Controlled_Phase_Shift_CUDA    (std::size_t control, std::size_t target, double phi);
    
    void SWAP       (std::size_t q1, std::size_t q2);
    void SWAP_OpenMP(std::size_t q1, std::size_t q2);
    void SWAP_CUDA  (std::size_t q1, std::size_t q2);
    
    void QFT();
    void QFT_OpenMP();
    void QFT_CUDA();

    size_t Measure() const;
    void   Print_State() const;
    const std::vector<std::complex<double>>& get_state() const {return state;}
};