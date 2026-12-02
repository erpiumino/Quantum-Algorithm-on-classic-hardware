#include "Quantum_Register.h"
#include <cuda_runtime.h>
#include <cmath>
#include <complex>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

using namespace std;

static void cuda_check(cudaError_t error, const char* operation)
{
    if (error != cudaSuccess) {
        throw runtime_error(
            string(operation) + ": " + cudaGetErrorString(error)
        );
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

struct DeviceComplex {
    double real;
    double imag;
};

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

__global__ void phase_shift_kernel(DeviceComplex* state, size_t state_size, size_t mask, double cos_phi, double sin_phi){
    
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;

    if (i >= state_size || !(i & mask))
        return;

    const double real = state[i].real;
    const double imag = state[i].imag;

    state[i].real = real * cos_phi - imag * sin_phi;
    state[i].imag = real * sin_phi + imag * cos_phi;
}

void Quantum_Register::Phase_Shift_CUDA(size_t target, double phi){

    if (target >= n_qubits)
        throw out_of_range("Indice del qubit non valido");

    const size_t state_size = state.size();
    const size_t mask = size_t{1} << target;

    vector<DeviceComplex> host_state(state_size);

    for (size_t i = 0; i < state_size; ++i) {
        host_state[i].real = state[i].real();
        host_state[i].imag = state[i].imag();
    }

    DeviceComplex* device_state = nullptr;

    try {
        cuda_check(
            cudaMalloc(
                reinterpret_cast<void**>(&device_state),
                state_size * sizeof(DeviceComplex)
            ),
            "cudaMalloc"
        );

        cuda_check(
            cudaMemcpy(
                device_state,
                host_state.data(),
                state_size * sizeof(DeviceComplex),
                cudaMemcpyHostToDevice
            ),
            "Copia host -> device"
        );

        constexpr int threads_per_block = 256;

        const int blocks = static_cast<int>(
            (state_size + threads_per_block - 1) / threads_per_block
        );

        phase_shift_kernel<<<blocks, threads_per_block>>>(
            device_state,
            state_size,
            mask,
            cos(phi),
            sin(phi)
        );

        cuda_check(cudaGetLastError(), "Avvio kernel Phase Shift");

        cuda_check(
            cudaMemcpy(
                host_state.data(),
                device_state,
                state_size * sizeof(DeviceComplex),
                cudaMemcpyDeviceToHost
            ),
            "Copia device -> host"
        );

        for (size_t i = 0; i < state_size; ++i) {
            state[i] = complex<double>(
                host_state[i].real,
                host_state[i].imag
            );
        }
    }
    catch (...) {
        if (device_state != nullptr) {
            cudaFree(device_state);
        }
        throw;
    }

    cuda_check(cudaFree(device_state), "cudaFree");
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

__global__ void controlled_phase_shift_kernel(DeviceComplex* state, size_t state_size, size_t control_mask, size_t target_mask, double cos_phi, double sin_phi){

    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;

    if (i >= state_size)
        return;

    // La fase si applica soltanto se entrambi i bit sono 1.
    if ((i & control_mask) && (i & target_mask)) {
        const double real = state[i].real;
        const double imag = state[i].imag;

        state[i].real = real * cos_phi - imag * sin_phi;
        state[i].imag = real * sin_phi + imag * cos_phi;
    }
}

void Quantum_Register::Controlled_Phase_Shift_CUDA(size_t control, size_t target, double phi){

    if (control >= n_qubits || target >= n_qubits)
        throw out_of_range("Indice del qubit non valido");

    if (control == target)
        throw invalid_argument("Control e target devono essere qubit distinti");

    const size_t state_size = state.size();

    const size_t control_mask = size_t{1} << control;

    const size_t target_mask = size_t{1} << target;

    vector<DeviceComplex> host_state(state_size);

    for (size_t i = 0; i < state_size; ++i) {
        host_state[i].real = state[i].real();
        host_state[i].imag = state[i].imag();
    }

    DeviceComplex* device_state = nullptr;

    try {
        cuda_check(
            cudaMalloc(
                reinterpret_cast<void**>(&device_state),
                state_size * sizeof(DeviceComplex)
            ),
            "cudaMalloc"
        );

        cuda_check(
            cudaMemcpy(
                device_state,
                host_state.data(),
                state_size * sizeof(DeviceComplex),
                cudaMemcpyHostToDevice
            ),
            "Copia host -> device"
        );

        constexpr int threads_per_block = 256;

        const int blocks = static_cast<int>(
            (state_size + threads_per_block - 1)
            / threads_per_block
        );

        controlled_phase_shift_kernel<<<blocks, threads_per_block>>>(
            device_state,
            state_size,
            control_mask,
            target_mask,
            cos(phi),
            sin(phi)
        );

        cuda_check(
            cudaGetLastError(),
            "Avvio kernel Controlled Phase Shift"
        );

        cuda_check(
            cudaMemcpy(
                host_state.data(),
                device_state,
                state_size * sizeof(DeviceComplex),
                cudaMemcpyDeviceToHost
            ),
            "Copia device -> host"
        );

        for (size_t i = 0; i < state_size; ++i) {
            state[i] = complex<double>(
                host_state[i].real,
                host_state[i].imag
            );
        }
    }
    catch (...) {
        if (device_state != nullptr) {
            cudaFree(device_state);
        }
        throw;
    }

    cuda_check(cudaFree(device_state), "cudaFree");
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

__global__ void hadamard_kernel(DeviceComplex* state, size_t state_size, size_t mask){

    const size_t pair = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t num_pairs = state_size / 2;

    if (pair >= num_pairs)
        return;

    unsigned target = 0;
    size_t temp = mask;

    while (temp > 1) {
        temp >>= 1;
        ++target;
    }

    const size_t low_mask = mask - 1;

    const size_t idx = ((pair >> target) << (target + 1)) | (pair & low_mask);

    const size_t j = idx | mask;

    constexpr double inv_sqrt2 = 0.70710678118654752440;

    const double ar = state[idx].real;
    const double ai = state[idx].imag;
    const double br = state[j].real;
    const double bi = state[j].imag;

    state[idx].real = (ar + br) * inv_sqrt2;
    state[idx].imag = (ai + bi) * inv_sqrt2;

    state[j].real = (ar - br) * inv_sqrt2;
    state[j].imag = (ai - bi) * inv_sqrt2;
}

void Quantum_Register::Hadamard_CUDA(size_t target){

    if (target >= n_qubits)
        throw out_of_range("Indice del qubit non valido");

    const size_t state_size = state.size();
    const size_t mask = size_t{1} << target;

    vector<DeviceComplex> host_state(state_size);

    for (size_t i = 0; i < state_size; ++i) {
        host_state[i].real = state[i].real();
        host_state[i].imag = state[i].imag();
    }

    DeviceComplex* device_state = nullptr;

    try {
        cuda_check(
            cudaMalloc(
                reinterpret_cast<void**>(&device_state),
                state_size * sizeof(DeviceComplex)
            ),
            "cudaMalloc"
        );

        cuda_check(
            cudaMemcpy(
                device_state,
                host_state.data(),
                state_size * sizeof(DeviceComplex),
                cudaMemcpyHostToDevice
            ),
            "Copia host -> device"
        );

        constexpr int threads_per_block = 256;

        const int blocks = static_cast<int>(
            (state_size / 2 + threads_per_block - 1)
            / threads_per_block
        );

        hadamard_kernel<<<blocks, threads_per_block>>>(
            device_state,
            state_size,
            mask
        );

        cuda_check(cudaGetLastError(), "Avvio kernel Hadamard");

        cuda_check(
            cudaMemcpy(
                host_state.data(),
                device_state,
                state_size * sizeof(DeviceComplex),
                cudaMemcpyDeviceToHost
            ),
            "Copia device -> host"
        );

        for (size_t i = 0; i < state_size; ++i) {
            state[i] = complex<double>(
                host_state[i].real,
                host_state[i].imag
            );
        }
    }
    catch (...) {
        if (device_state != nullptr) {
            cudaFree(device_state);
        }
        throw;
    }

    cuda_check(cudaFree(device_state), "cudaFree");
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

__global__ void swap_kernel(DeviceComplex* state, size_t state_size, size_t mask1, size_t mask2){

    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;

    if (i >= state_size)
        return;

    const bool bit1 = (i & mask1) != 0;
    const bool bit2 = (i & mask2) != 0;

    if (bit1 && !bit2) {
        const size_t j = i ^ mask1 ^ mask2;

        const DeviceComplex temp = state[i];
        state[i] = state[j];
        state[j] = temp;
    }
}

void Quantum_Register::SWAP_CUDA(size_t q1, size_t q2){

    if (q1 >= n_qubits || q2 >= n_qubits)
        throw out_of_range("Indice del qubit non valido");

    if (q1 == q2)
        return;

    const size_t state_size = state.size();
    const size_t mask1 = size_t{1} << q1;
    const size_t mask2 = size_t{1} << q2;

    vector<DeviceComplex> host_state(state_size);

    for (size_t i = 0; i < state_size; ++i) {
        host_state[i].real = state[i].real();
        host_state[i].imag = state[i].imag();
    }

    DeviceComplex* device_state = nullptr;

    try {
        cuda_check(
            cudaMalloc(
                reinterpret_cast<void**>(&device_state),
                state_size * sizeof(DeviceComplex)
            ),
            "cudaMalloc"
        );

        cuda_check(
            cudaMemcpy(
                device_state,
                host_state.data(),
                state_size * sizeof(DeviceComplex),
                cudaMemcpyHostToDevice
            ),
            "Copia host -> device"
        );

        constexpr int threads_per_block = 256;

        const int blocks = static_cast<int>(
            (state_size + threads_per_block - 1)
            / threads_per_block
        );

        swap_kernel<<<blocks, threads_per_block>>>(
            device_state,
            state_size,
            mask1,
            mask2
        );

        cuda_check(cudaGetLastError(), "Avvio kernel SWAP");

        cuda_check(
            cudaMemcpy(
                host_state.data(),
                device_state,
                state_size * sizeof(DeviceComplex),
                cudaMemcpyDeviceToHost
            ),
            "Copia device -> host"
        );

        for (size_t i = 0; i < state_size; ++i) {
            state[i] = complex<double>(
                host_state[i].real,
                host_state[i].imag
            );
        }
    }
    catch (...) {
        if (device_state != nullptr) {
            cudaFree(device_state);
        }
        throw;
    }

    cuda_check(cudaFree(device_state), "cudaFree");
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

void Quantum_Register::QFT_CUDA(){

    const size_t state_size = state.size();

    if (state_size == 0 || n_qubits == 0)
        return;

    DeviceComplex* d_state = nullptr;

    cuda_check(
        cudaMalloc(
            reinterpret_cast<void**>(&d_state),
            state_size * sizeof(DeviceComplex)
        ),
        "QFT_CUDA: cudaMalloc"
    );

    vector<DeviceComplex> host_state(state_size);

    for (size_t i = 0; i < state_size; ++i) {
        host_state[i].real = state[i].real();
        host_state[i].imag = state[i].imag();
    }

    cuda_check(
        cudaMemcpy(
            d_state,
            host_state.data(),
            state_size * sizeof(DeviceComplex),
            cudaMemcpyHostToDevice
        ),
        "QFT_CUDA: cudaMemcpy HostToDevice"
    );

    constexpr int threads = 256;

    const int blocks_state = static_cast<int>((state_size + threads - 1) / threads);

    const size_t num_pairs = state_size / 2;

    const int blocks_pairs = static_cast<int>((num_pairs + threads - 1) / threads);

    const double pi = acos(-1.0);

    for (size_t j = n_qubits; j-- > 0;) {

        for (size_t k = j + 1; k < n_qubits; ++k) {

            const double phi = pi / static_cast<double>(size_t{1} << (k - j));

            const size_t control_mask = size_t{1} << k;
            const size_t target_mask = size_t{1} << j;

            controlled_phase_shift_kernel<<<blocks_state, threads>>>(
                d_state,
                state_size,
                control_mask,
                target_mask,
                cos(phi),
                sin(phi)
            );

            cuda_check(
                cudaGetLastError(),
                "QFT_CUDA: controlled_phase_shift_kernel launch"
            );
        }

        const size_t target_mask = size_t{1} << j;

        hadamard_kernel<<<blocks_pairs, threads>>>(
            d_state,
            state_size,
            target_mask
        );

        cuda_check(
            cudaGetLastError(),
            "QFT_CUDA: hadamard_kernel launch"
        );
    }

    for (size_t j = 0; j < n_qubits / 2; ++j) {

        const size_t mask1 = size_t{1} << j;
        const size_t mask2 = size_t{1} << (n_qubits - 1 - j);

        swap_kernel<<<blocks_state, threads>>>(
            d_state,
            state_size,
            mask1,
            mask2
        );

        cuda_check(
            cudaGetLastError(),
            "QFT_CUDA: swap_kernel launch"
        );
    }

    cuda_check(
        cudaMemcpy(
            host_state.data(),
            d_state,
            state_size * sizeof(DeviceComplex),
            cudaMemcpyDeviceToHost
        ),
        "QFT_CUDA: cudaMemcpy DeviceToHost"
    );

    for (size_t i = 0; i < state_size; ++i) {
        state[i] = complex<double>(
            host_state[i].real,
            host_state[i].imag
        );
    }

    cuda_check(
        cudaFree(d_state),
        "QFT_CUDA: cudaFree"
    );
}