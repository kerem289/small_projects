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
    size_t curr_batch_size = 0;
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
        
        kernel_count = dimensions.size()/2;

        kernels.reserve(kernel_depth);
        for (size_t i = 0; i < kernel_count; ++i) {
            generateKernel(dimensions, i);
        }

        out_width = input_width + 2 * padding;
        out_height = out_height + 2 * padding;
        

        output.resize(out_width * out_height * kernel_depth * batch_size);
        last_input.resize(input_width * input_height * input_depth * batch_size, 0.f);
        delta0.resize(input_width * input_height * input_depth * batch_size, 0.f);
    }

    void generateKernel(std::vector<size_t>& dimensions, size_t version) {
        size_t w = dimensions[version * 2];
        size_t h = dimensions[version * 2 + 1];
        Kernel kernel(w, h, kernel_depth);
        generateHeValues(kernel.ker, w * h * kernel_depth); // the function name is a type but won't fix it :)
        kernels.push_back(kernel);
    }

    // is this correct???
    void calculate(std::vector<float>& input, size_t curr_batch) {
        if (curr_batch == 0 || curr_batch > batch_size) {
            throw std::invalid_argument("Invalid batch size in mConv::calculate");
        }
        std::copy_n(input.data(), curr_batch * input_width * input_height * input_depth, last_input.data());
        curr_batch_size = curr_batch;
        // you actually dont need double for loop. Change that later (not now)
        #pragma omp parallel for if(curr_batch >= 8)
        for (size_t b = 0; b < curr_batch_size; ++b) {
            const float* in_ptr = input.data() + b * input_width * input_height * kernel_depth;
            float* out_ptr = output.data() + b * out_size;
            for (size_t k = 0; k < kernel_count; ++k) {
                const Kernel& kernel = kernels[k];
                for (size_t sy = 0; sy < input_height; sy += kernel.height) {
                    for (size_t sx = 0; sx < input_width; sx += kernel.width) {
                        for (size_t kernel_y = 0; kernel_y < kernel.height; ++kernel_y) {
                            if (sy + kernel_y < padding || sy + kernel_y >= input_height + padding) {
                                continue;
                            }
                            for (size_t kernel_x = 0; kernel_x < kernel.width; ++kernel_x) {
                                if (sx + kernel_x < padding || sx + kernel_x >= input_width + padding) {
                                    continue;
                                }

                                const size_t src_idx = ((sy + kernel_y - padding) * input_width + (sx + kernel_x - padding)) * inpu_depth;
                                const size_t kernel_idx = (kernel_y * kernel_width + kernel_x) * input_depth;
                                for (size_t c = 0; c < input_depth; ++c) {
                                    in_ptr[src_idx + c] = in_ptr[src_idx + c] * kernel.ker[kernel_idx + c];
                                }
                            }
                        }
                    }
                }
            }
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