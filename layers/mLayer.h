#pragma once

#include <cstddef>
#include <stdexcept>
#include <vector>
#include <cstdlib>
#include <cstring>
#include <random>
#include <utility>
#include "../util/utils.h"
#include "error.h"
#include "activation.h"

struct Kernel {
    size_t width;
    size_t height;
    size_t depth;
    float bias;
    std::vector<float> ker;

    Kernel(size_t w, size_t h, size_t d) : width(w), height(h), depth(d) {
        ker.resize(width * height * depth);
        bias = 0.0f;
    }
};

class mLayer { // my thingy
public:

    size_t input_width;
    size_t input_height;
    size_t input_depth;
    size_t out_width;
    size_t out_height;
    size_t padding;
    size_t kernel_amount;
    size_t batch_size;
    size_t kernel_depth;
    size_t kernel_count;
    std::vector<Kernel> kernels;
    std::vector<float> output;
    std::vector<float> last_input;
    std::vector<float> activation_result;
    std::vector<float> activation_derivative;
    std::vector<float> delta0; // error passed to previous layer
    std::vector<float> d_ker;
    std::vector<float> d_bias;
    void (*activation_function)(float* __restrict matrix, float* __restrict out, size_t total_elements);
    void (*activation_func_derivative)(float* __restrict matrix, float* __restrict out, size_t total_elements);

    // out_dim = kernel_depth
    // dimensions = kw1, kh1, kw2, kh2, ...
    explicit mConv(std::vector<size_t>& dimensions, size_t kd, size_t id, size_t iw, size_t ih, size_t pd, size_t bs) :
    input_width(iw), input_height(ih), padding(pd), batch_size(bs), input_depth(id), kernel_depth(kd){

        kernels.reserve(kernel_depth);
        for (size_t i = 0; i < amount; ++i) {
            generateKernel();
        }

        out_width = input_width + 2 * padding;
        out_height = out_height + 2 * padding;

        output.resize(out_width * out_height * kernel_depth * batch_size);
        last_input.resize(input_width * input_height * input_depth * batch_size, 0.f);
        delta0.resize(input_width * input_height * input_depth * batch_size, 0.f);

        

    }

    void generateKernel() {
        Kernel kernel(kernel_width, kernel_height, kernel_depth);
        generateHeValues(kernel.ker, kernel_width * kernel_height * kernel_depth); // the function name is a type but won't fix it :)
        kernels.push_back(kernel);
    }

    void calculate(std::vector<float>& input, size_t curr_batch) {
        if (curr_batch == 0 || curr_batch > batch_size) {
            throw std::invalid_argument("Invalid batch size in mConv::calculate");
        }

        
    }

    void backwards(const float* __restrict error, bool is_last_layer = false) {
        
    }

    void updateLayer(const float learning_rate) {

    }

    void setActivationFunction(void (*func)(float* __restrict matrix, float* __restrict out, size_t total_elements)) {
        activation_function = func;
    }

    void applyActivationFunction() {
        activation_function(output.data(), activation_result.data(), curr_batch_size * out_size);
    }

    void setActivationDerivative(void (*func)(float* __restrict matrix, float* __restrict out, size_t total_elements)) {
        activation_func_derivative = func;
    }

    void applyActivationDerivative() {
        activation_func_derivative(output.data(), activation_derivative.data(), curr_batch_size * out_size);
    }
};

class upConv {
public:

};