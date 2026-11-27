#include <iostream>
#include <string>
#include <vector>
#include <cmath>
#include <complex>
#include <cstddef>
#include <stdexcept>
#include "Quantum_Register.h"

using namespace std;

int main(int argc, char* argv[]){
    try{

        //Costruzione Registro e error handling
        Quantum_Register q(argc, argv);

        //2 Algoritmo
        q.Hadamard(1);
        cout << q.Measure() << endl;

    }
    catch(const exception& error){
        cerr << "QFT: " << error.what() << endl;
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}