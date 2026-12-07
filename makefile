CXX = g++
NVCC = /usr/local/cuda-13.0/bin/nvcc

CXXFLAGS = -std=c++17 -O2 -Wall -Wextra -Wpedantic -fopenmp -Iinclude
NVCCFLAGS = -std=c++17 -O2 -Iinclude -Xcompiler=-fopenmp

TARGET = quantum_simulator
COMPARISON = comparison_runner

CPP_SRC = main.cpp src/Quantum_Register.cpp src/Quantum_OpenMP.cpp
CUDA_SRC = src/Quantum_CUDA.cu

CPP_OBJ = $(CPP_SRC:.cpp=.o)
CUDA_OBJ = $(CUDA_SRC:.cu=.o)
OBJ = $(CPP_OBJ) $(CUDA_OBJ)

COMPARISON_OBJ = comparison/comparison.o

all: $(TARGET)

$(TARGET): $(OBJ)
	$(NVCC) $(NVCCFLAGS) -o $@ $^

$(COMPARISON): $(COMPARISON_OBJ) src/Quantum_Register.o src/Quantum_OpenMP.o src/Quantum_CUDA.o
	$(NVCC) $(NVCCFLAGS) -o $@ $^

%.o: %.cpp
	$(CXX) $(CXXFLAGS) -c $< -o $@

%.o: %.cu
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

clean:
	rm -f $(OBJ) $(COMPARISON_OBJ) $(TARGET) $(COMPARISON)

.PHONY: all clean