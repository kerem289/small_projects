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

// add stride to convolutional layer so it works (do this later not now)
// add batch size (later)
// add pooling (later)
// make model class that can take any type (later)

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

class mConv {
public:

    size_t input_width;
    size_t input_height;
    size_t kernel_width;
    size_t in_single_size;
    size_t kernel_height;
    size_t kernel_depth; // = input_channel
    size_t out_width;
    size_t out_height;
    size_t out_single_size;
    size_t out_size;
    size_t stride;
    size_t padding;
    size_t padded_width;
    size_t padded_height;
    size_t batch_size;
    size_t k_amount;
    size_t curr_batch_size = 0;
    std::vector<Kernel> kernels;
    std::vector<float> output;
    std::vector<float> last_input;
    std::vector<float> activation_result;
    std::vector<float> activation_derivative;
    std::vector<float> delta0;
    std::vector<float> d_ker;
    std::vector<float> d_bias;
    void (*activation_function)(float* __restrict matrix, float* __restrict out, size_t total_elements);
    void (*activation_func_derivative)(float* __restrict matrix, float* __restrict out, size_t total_elements);

    explicit mConv(size_t kw, size_t kh, size_t kd, size_t iw, size_t ih, size_t amount, size_t st, size_t pd, size_t bs) : 
        kernel_width(kw), kernel_height(kh), kernel_depth(kd), input_width(iw), input_height(ih), k_amount(amount),
        stride(st), padding(pd), batch_size(bs) {
        // kd = input_channel
        // @args kernel width, kernel height, kernel dimension, input width, input height, amount of kernel
        // out_width = (input_width - kernel_width + 1)
        // amount = out_dimension
        kernels.reserve(amount);
        for (size_t i = 0; i < amount; ++i) {
            generateKernel();
        }
        padded_width = input_width + 2 * padding;
        padded_height = input_height + 2 * padding;
        out_width = (padded_width - kernel_width) / stride + 1;
        out_height = (padded_height - kernel_height) / stride + 1;
        out_single_size = out_width * out_height;
        out_size = amount * out_width * out_height;
        in_single_size = input_width * input_height * kernel_depth;

        output.resize(out_size * bs);
        activation_result.resize(out_size * bs);
        activation_derivative.resize(out_size * bs);
        delta0.resize(input_height * input_width * kernel_depth * bs, 0.f);
        d_ker.resize(kernel_width * kernel_height * kernel_depth * amount, 0.f);
        d_bias.resize(amount, 0.f);
        last_input.resize(input_width * input_height * kernel_depth * bs);

    }

    void generateKernel() {
        Kernel kernel(kernel_width, kernel_height, kernel_depth);
        generateHeValues(kernel.ker, kernel_width * kernel_height * kernel_depth);
        kernels.push_back(kernel);
    }

    void calculate(std::vector<float>& input, size_t curr_batch) {
        if (curr_batch == 0 || curr_batch > batch_size) {
            throw std::invalid_argument("Invalid batch size in mConv::calculate");
        }
        if (input.size() != batch_size * in_single_size && input.size() != curr_batch * in_single_size) {
            throw std::invalid_argument("Input size mismatch in mConv::calculate");
        }
        // I will optimize this later (less loop). For now, leave it
        std::copy_n(input.data(), curr_batch * in_single_size, last_input.data());
        curr_batch_size = curr_batch;
        #pragma omp parallel for if(curr_batch >= 8)
        for (size_t b = 0; b < curr_batch; ++b) {
            const float* in_ptr = input.data() + b * input_width * input_height * kernel_depth;
            float* out_ptr = output.data() + b * out_size;
            for (size_t k = 0; k < kernels.size(); ++k) {
                const Kernel& kernel = kernels[k];
                for (size_t y = 0, out_y = 0; out_y < out_height; y += stride, ++out_y) {
                    for (size_t x = 0, out_x = 0; out_x < out_width; x += stride, ++out_x) {
                        float sum = 0.f;
                        for (size_t kernel_y = 0; kernel_y < kernel_height; ++kernel_y) {
                            if (y + kernel_y < padding || y + kernel_y >= input_height + padding) {
                                continue;
                            }
                            for (size_t kernel_x = 0; kernel_x < kernel_width; ++kernel_x) {
                                if (x + kernel_x < padding || x + kernel_x >= input_width + padding) {
                                    continue;
                                }
                                const size_t src_idx = ((y + kernel_y - padding) * input_width + (x + kernel_x - padding)) * kernel_depth;
                                const size_t kernel_idx = (kernel_y * kernel_width + kernel_x) * kernel_depth;
                                for (size_t c = 0; c < kernel_depth; ++c) {
                                    sum += in_ptr[src_idx + c] * kernel.ker[kernel_idx + c];
                                }
                            }
                        }
                        out_ptr[(out_y * out_width + out_x) * kernels.size() + k] = sum + kernel.bias;
                    }
                }
            }
        }
        
    }

    void backwards(const float* __restrict error, bool is_last_layer = false) {
        std::fill(delta0.begin(), delta0.begin() + curr_batch_size * in_single_size, 0.f);
        std::fill(d_bias.begin(), d_bias.end(), 0.f);
        std::fill(d_ker.begin(), d_ker.end(), 0.f); // Temporary gradient buffer

        #pragma omp parallel if(curr_batch_size >= 8)
        {
            std::vector<float> local_d_ker(d_ker.size(), 0.f);
            std::vector<float> local_d_bias(d_bias.size(), 0.f);

            #pragma omp for nowait
            for (size_t b = 0; b < curr_batch_size; ++b) {
                for (size_t k = 0; k < kernels.size(); ++k) {
                    float total_error = 0.f;
                    Kernel& kernel = kernels[k];
                    const float* error_b = error + b * out_size;
                    const float* deriv_b = activation_derivative.data() + b * out_size;
                    const float* last_b = last_input.data() + b * in_single_size;
                    float* d0_b = delta0.data() + b * in_single_size;
                    for (size_t y = 0, out_y = 0; out_y < out_height; y += stride, ++out_y) {
                        for (size_t x = 0, out_x = 0; out_x < out_width; x += stride, ++out_x) {
                            const size_t out_idx = (out_y * out_width + out_x) * kernels.size() + k;
                            float delta = is_last_layer ? error_b[out_idx] : error_b[out_idx] * deriv_b[out_idx];
                            for (size_t c = 0; c < kernel_depth; ++c) {
                                for (size_t kernel_y = 0; kernel_y < kernel_height; ++kernel_y) {
                                    if (y + kernel_y < padding || y + kernel_y >= input_height + padding) {
                                        continue;
                                    }
                                    for (size_t kernel_x = 0; kernel_x < kernel_width; ++kernel_x) {
                                        if (x + kernel_x < padding || x + kernel_x >= input_width + padding) {
                                            continue;
                                        }
                                        const size_t src_idx = ((y + kernel_y - padding) * input_width + (x + kernel_x - padding)) * kernel_depth + c;
                                        const size_t kernel_idx = ((kernel_y * kernel_width + kernel_x) * kernel_depth + c);
                                        d0_b[src_idx] += kernel.ker[kernel_idx] * delta;
                                        local_d_ker[kernel_idx + k * kernel_width * kernel_height * kernel_depth] += last_b[src_idx] * delta;
                                    }
                                }
                            }
                            total_error += delta;
                        }
                    }
                    local_d_bias[k] += total_error;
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