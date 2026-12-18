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
    std::vector<size_t> kernel_offsets;
    void (*activation_function)(float* __restrict matrix, float* __restrict out, size_t total_elements);
    void (*activation_func_derivative)(float* __restrict matrix, float* __restrict out, size_t total_elements);

    // out_dim = kernel_depth
    // dimensions = kw1, kh1, kw2, kh2, ...
    explicit mLayer(std::vector<size_t>& dimensions, size_t id, size_t iw, size_t ih, size_t bs)
    : input_width(iw), input_height(ih), input_depth(id), batch_size(bs),
        activation_function(nullptr), activation_func_derivative(nullptr) {
        kernel_count = dimensions.size() / 2;
        kernel_depth = input_depth;
        out_depth = input_depth;
        out_width = input_width;
        out_height = input_height;

        in_size = input_depth * input_width * input_height;
        out_size = out_depth * out_width * out_height;

        kernels.reserve(kernel_count);
        kernel_offsets.reserve(kernel_count);
        kernel_size = 0; // Sum of all kernel weights (not product!)

        for (size_t i = 0; i < kernel_count; ++i) {
            kernel_offsets.push_back(kernel_size);
            generateKernel(dimensions, i);
            kernel_size += kernels.back().ker.size();
        }

        output.resize(out_size * batch_size, 0.f);
        last_input.resize(in_size * batch_size, 0.f);
        activation_result.resize(out_size * batch_size, 0.f);
        activation_derivative.resize(out_size * batch_size, 0.f);
        delta0.resize(in_size * batch_size, 0.f);
        d_bias.resize(kernel_count, 0.f);
        d_ker.resize(kernel_size, 0.f);
    }


    void generateKernel(std::vector<size_t>& dimensions, size_t version) {
        size_t w = dimensions[version * 2];
        size_t h = dimensions[version * 2 + 1];
        Kernel kernel(w, h, kernel_depth);
        generateHeValues(kernel.ker, w * h * kernel_depth); // the function name is a type but won't fix it :)
        kernels.push_back(kernel);
    }

    void calculate(std::vector<float>& input, size_t curr_batch) {
        if (curr_batch == 0 || curr_batch > batch_size) {
            throw std::invalid_argument("Invalid batch size in mLayer::calculate");
        }
        curr_batch_size = curr_batch;
        std::copy_n(input.data(), curr_batch_size * in_size, last_input.data());
        std::fill_n(output.begin(), curr_batch_size * out_size, 0.f);

        #pragma omp parallel for if(curr_batch >= 8)
        for (size_t b = 0; b < curr_batch_size; ++b) {
            const float* in_ptr = input.data() + b * in_size;
            float* out_ptr = output.data() + b * out_size;

            for (size_t k = 0; k < kernel_count; ++k) {
                const Kernel& kernel = kernels[k];
                for (size_t y = 0; y < input_height; y += kernel.height) {
                    const size_t max_ky = std::min(kernel.height, input_height - y);
                    for (size_t x = 0; x < input_width; x += kernel.width) {
                        const size_t max_kx = std::min(kernel.width, input_width - x);
                        for (size_t kernel_y = 0; kernel_y < max_ky; ++kernel_y) {
                            for (size_t kernel_x = 0; kernel_x < max_kx; ++kernel_x) {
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
        std::fill_n(delta0.begin(), curr_batch_size * in_size, 0.f);
        std::fill(d_bias.begin(), d_bias.end(), 0.f);
        std::fill(d_ker.begin(), d_ker.end(), 0.f);

        #pragma omp parallel if(curr_batch_size >= 8)
        {
            std::vector<float> local_d_ker(d_ker.size(), 0.f);
            std::vector<float> local_d_bias(d_bias.size(), 0.f);

            #pragma omp for
            for (size_t b = 0; b < curr_batch_size; ++b) {
                const float* error_b = error + b * out_size;
                const float* deriv_b = activation_derivative.data() + b * out_size;
                const float* last_b = last_input.data() + b * in_size;
                float* d0_b = delta0.data() + b * in_size;

                for (size_t k = 0; k < kernels.size(); ++k) {
                    const Kernel& kernel = kernels[k];
                    const size_t k_offset = kernel_offsets[k];

                    for (size_t y = 0; y < out_height; y += kernel.height) {
                        const size_t max_ky = std::min(kernel.height, out_height - y);
                        for (size_t x = 0; x < out_width; x += kernel.width) {
                            const size_t max_kx = std::min(kernel.width, out_width - x);
                            for (size_t kernel_y = 0; kernel_y < max_ky; ++kernel_y) {
                                for (size_t kernel_x = 0; kernel_x < max_kx; ++kernel_x) {
                                    const size_t kernel_idx = (kernel_y * kernel.width + kernel_x) * kernel_depth;
                                    const size_t src_idx = ((y + kernel_y) * input_width + (x + kernel_x)) * input_depth;
                                    for (size_t c = 0; c < input_depth; ++c) {
                                        const size_t idx = src_idx + c;
                                        const float delta = is_last_layer ? error_b[idx] : error_b[idx] * deriv_b[idx];
                                        d0_b[idx] += kernel.ker[kernel_idx + c] * delta;
                                        local_d_ker[k_offset + kernel_idx + c] += last_b[idx] * delta;
                                        local_d_bias[k] += delta;
                                    }
                                }
                            }
                        }
                    }
                }
            }

            #pragma omp critical
            {
                for (size_t i = 0; i < d_ker.size(); ++i) d_ker[i] += local_d_ker[i];
                for (size_t k = 0; k < d_bias.size(); ++k) d_bias[k] += local_d_bias[k];
            }
        }
    }

    void updateLayer(const float learning_rate) {
        const float scale = learning_rate / static_cast<float>(curr_batch_size);
        for (size_t k = 0; k < kernels.size(); ++k) {
            Kernel& kernel = kernels[k];
            const float* d_ker_k = d_ker.data() + kernel_offsets[k]; // ✅ Exact offset for kernel k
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