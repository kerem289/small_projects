#include <iostream>
#include <vector>
#include <cstring>
#include <string>
#include <algorithm>
#include <numeric>
#include <random>
#include <cassert>

#include "mLayer.h"

#include "../util/utils.h"
#include "../models/read_csv.h"
#include "linear.h"
#include "../util/split_data.h"

// c++ -O3 -march=native -fopenmp mLayer.cpp ../util/utils.cpp -o main


int main() {
    std::vector<size_t> kernels = {2,2,3,3};
    
    constexpr size_t width = 6;
    constexpr size_t height = 6;
    constexpr size_t depth = 2;
    constexpr size_t batch_size = 1;
    constexpr size_t total_size = width * height * depth * batch_size;
    float learning_rate = 0.0001;
    std::vector<float> input_data(width * height * depth, 1.f);
    std::vector<float> actual(width * height * depth, 0.5f);
    
    mLayer layer(kernels, depth, width, height, batch_size);
    // layer.setActivationFunction(ReLU);
    // layer.setActivationDerivative(deriv_ReLU);

    for (int i = 0; i < 100; ++i) {
        layer.calculate(input_data, batch_size);
        std::vector<float> error(total_size);
        merror(layer.output.data(), actual.data(), error.data(), total_size);
        layer.backwards(error.data(), true);
        layer.updateLayer(learning_rate);
        std::cout << "starting " << i << "th operation" << "\n";
        std::cout << layer.output[0] << " -- " << actual[0] << "\n";
        std::cout << error[0] << "\n";
    }



    /*
    for (int i = 0; i < layer.kernels.size(); ++i) {
        for (int j = 0; j < layer.kernels[i].ker.size(); ++j) {
            if (j % (layer.kernels[i].width * layer.kernels[i].depth) == 0 && j != 0) {
                std::cout << "\n";
            }
            std::cout << layer.kernels[i].ker[j] << " ";

        }
        std::cout << "\n";
        std::cout << "\n";
    }
    std::cout << "\n";
    std::cout << "--------" << "\n";

    for (int i = 0; i < layer.output.size(); ++i) {
        if (i % (width * depth) == 0) {
            std::cout << "\n";
        }

        std::cout << layer.output[i] << " ";
    }
    std::cout << "\n";
    */

    return 0;
}