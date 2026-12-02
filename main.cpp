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

        //Controllo modalità
        string mode = q.get_mode();

        //QFT in base alla modalità
        if (mode == "s")
            q.QFT();
        else if (mode == "o")
            q.QFT_OpenMP();
        else if (mode == "c")
            q.QFT_CUDA();

        // Stampa stato
        q.Print_State();

    }
    catch(const exception& error){
        cerr << "QFT: " << error.what() << endl;
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}