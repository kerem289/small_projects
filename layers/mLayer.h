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
    size_t out_depth;
    size_t batch_size;
    size_t kernel_depth;
    size_t kernel_count; // same as input_depth
    size_t kernel_size;
    size_t curr_batch_size = 0;
    size_t out_size;
    size_t in_size;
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
    explicit mLayer(std::vector<size_t>& dimensions, size_t id, size_t iw, size_t ih, size_t bs) :
    input_width(iw), input_height(ih), batch_size(bs), input_depth(id) {
        kernel_count = dimensions.size()/2;
        kernel_size = 1;
        kernel_depth = input_depth;
        out_depth = input_depth;
        kernels.reserve(kernel_count);
        for (size_t i = 0; i < kernel_count; ++i) {
            generateKernel(dimensions, i);
        }

        out_width = input_width;
        out_height = input_height;

        out_size = input_depth * out_width * out_height;
        in_size = input_depth * input_width * input_height;
        
        output.resize(out_width * out_height * kernel_depth * batch_size);
        
        last_input.resize(in_size * batch_size);
        delta0.resize(in_size * batch_size, 0.f);
        d_bias.resize(kernel_count, 0.f);
        
        for (auto& i : dimensions) {
            kernel_size *= i;
        }
        d_ker.resize(kernel_size * bs, 0.f);
        
    }

    void generateKernel(std::vector<size_t>& dimensions, size_t version) {
        size_t w = dimensions[version * 2];
        size_t h = dimensions[version * 2 + 1];
        Kernel kernel(w, h, kernel_depth);
        generateHeValues(kernel.ker, w * h * kernel_depth); // the function name is a type but won't fix it :)
        kernels.push_back(kernel);
    }

    // is this correct???
    void calculate(std::vector<float>& input, size_t curr_batch) { // !! make sure image dimensionality matches
        if (curr_batch == 0 || curr_batch > batch_size) {
            throw std::invalid_argument("Invalid batch size in mConv::calculate");
        }
        std::copy_n(input.data(), curr_batch * input_width * input_height * input_depth, last_input.data());
        std::fill(output.begin(), output.end(), 0.f);
        curr_batch_size = curr_batch;
        // you actually dont need double for loop. Change that later (not now)
        #pragma omp parallel for if(curr_batch >= 8)
        for (size_t b = 0; b < curr_batch_size; ++b) {
            float* in_ptr = input.data() + b * input_width * input_height * input_depth;
            // here, in_ptr = out_ptr thats why we dont need out_ptr
            float* out_ptr = output.data() + b * out_width * out_height * out_depth;
            for (size_t k = 0; k < kernel_count; ++k) {
                const Kernel& kernel = kernels[k];
                for (size_t y = 0; y < input_height; y += kernel.height) {
                    for (size_t x = 0; x < input_width; x += kernel.width) {
                        for (size_t kernel_y = 0; kernel_y < kernel.height; ++kernel_y) {
                            for (size_t kernel_x = 0; kernel_x < kernel.width; ++kernel_x) {
                                const size_t src_idx = ((y + kernel_y) * input_width + (x + kernel_x)) * input_depth;
                                const size_t kernel_idx = (kernel_y * kernel.width + kernel_x) * input_depth;
                                for (size_t c = 0; c < input_depth; ++c) {
                                    out_ptr[src_idx + c] += in_ptr[src_idx + c] * kernel.ker[kernel_idx + c] + kernel.bias;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    void backwards(const float* __restrict error, bool is_last_layer = false) {
        std::fill(delta0.begin(), delta0.begin() + curr_batch_size * input_width * input_height * input_depth, 0.f);
        std::fill(d_bias.begin(), d_bias.end(), 0.f);
        std::fill(d_ker.begin(), d_ker.end(), 0.f); // Temporary gradient buffer

        #pragma omp parallel if(curr_batch_size >= 8)
        {
            std::vector<float> local_d_ker(d_ker.size(), 0.f);
            std::vector<float> local_d_bias(d_bias.size(), 0.f);
            
            #pragma omp for
            for (size_t b = 0; b < curr_batch_size; ++b) {
                for (size_t k = 0; k < kernels.size(); ++k) {
                    Kernel& kernel = kernels[k];
                    const float* error_b = error + b * out_size;
                    const float* deriv_b = activation_derivative.data() + b * out_size;
                    const float* last_b = last_input.data() + b * in_size;
                    float* d0_b = delta0.data() + b * in_single_size;

                    for (size_t y = 0; y < out_height; y += kernel.height) {
                        for (size_t x = 0; x < out_width; ++x) {
                            const size_t out_idx = (y * out_width + x);
                            float delta = is_last_layer ? error_b[out_idx] : error_b[out_idx] * deriv_b[out_idx];
                            for (size_t kernel_y = 0; kernel_y < kernel.height; ++kernel_y) {
                                for (size_t kernel_x = 0; kernel_x < kernel.width; ++kernel_x) {
                                    const size_t kernel_idx = (kernel_y * kernel.width + kernel_x) * kernel_depth;
                                    const size_t src_idx = ((y + kernel_y) * input_width + (x + kernel_x)) * input_depth;
                                    for (size_t c = 0; c < input_depth; ++c) {
                                        d0_b[src_idx + c] += kernel.ker[kernel_idx + c] * delta;
                                        local_d_ker[(kernel_idx + c) + k * kernel.width * kernel.height * kernel.depth] += last_b[src_idx + c] * delta;
                                    }
                                }
                            }
                            local_d_bias[k] += bias;
                        }
                    }
                }
            }

            #pragma omp critical
            {
                for (size_t i = 0; i < d_ker.size(); ++i) {
                    d_ker[i] += local_d_ker[i];
                }
                for (size_t k = 0; k < d_bias.size(); ++k) {
                    d_bias[k] += local_d_bias[k];
                }
            }
        }
    }

    void updateLayer(const float learning_rate) {
        const float scale = learning_rate / static_cast<float>(curr_batch_size);
        for (size_t k = 0; k < kernels.size(); ++k) {
            Kernel& kernel = kernels[k];
            const float* d_ker_k = d_ker.data() + k * kernel.ker.size();
            for (size_t i = 0; i < kernel.ker.size(); ++i) {
                kernel.ker[i] -= d_ker_k[i] * scale;
            }

            kernel.bias -= d_bias[k] * scale;
        }
    }

    void setActivationFunction(void (*func)(float* __restrict matrix, float* __restrict out, size_t total_elements)) {
        activation_function = func;
    }

    void applyActivationFunction() {
        activation_function(output.data(), activation_result.data(), curr_batch_size * in_size);
    }

    void setActivationDerivative(void (*func)(float* __restrict matrix, float* __restrict out, size_t total_elements)) {
        activation_func_derivative = func;
    }

    void applyActivationDerivative() {
        activation_func_derivative(output.data(), activation_derivative.data(), curr_batch_size * in_size);
    }
};

class upConv {
public:

};