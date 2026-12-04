#pragma once

#include <vector>
#include "../util/utils.h"
#include <random>
#include "activation.h"
#include <string>
#include "error.h"
#include <algorithm>
#include <stdexcept>

class LinearLayer{
public:

    size_t input_width;
    size_t input_height;
    size_t out_width;
    size_t out_height;
    size_t batch_size;
    size_t curr_batch_size = 0;
    std::vector<float> weights;
    std::vector<float> bias;
    std::vector<float> output;
    std::vector<float> last_input;
    std::vector<float> activation_result;
    std::vector<float> activation_derivative;
    std::vector<float> delta0;
    std::vector<float> d_weights; // same size as weights: out_width * input_width
    std::vector<float> d_bias;    // same size as bias: out_width
    void (*activation_function)(float* __restrict matrix, float* __restrict out, size_t total_elements);
    void (*activation_func_derivative)(float* __restrict matrix, float* __restrict out, size_t total_elements);

    explicit LinearLayer(size_t wi, size_t wo, size_t bs) : input_width(wi), out_width(wo), batch_size(bs) {
        // output width = weights height
        // input width = weights width
        input_height = 1;
        out_height = 1;
        bias.resize(wo, 0.f);
        weights.resize(wi * wo); // wo row wi column

        d_weights.resize(wi * wo, 0.f);
        d_bias.resize(wo, 0.f);
        
        output.resize(bs * wo);
        activation_result.resize(bs * wo);
        activation_derivative.resize(bs * wo);
        delta0.resize(bs * wi, 0.f);
        last_input.resize(bs * wi);

        generateHeValues(weights, wi);
    }

    void calculate(std::vector<float>& input, size_t cur_batch) {
        if (cur_batch == 0 || cur_batch > batch_size) {
            throw std::invalid_argument("Invalid batch size in LinearLayer::calculate");
        }
        if (input.size() != batch_size * input_width && input.size() != cur_batch * input_width) {
            throw std::invalid_argument("Input size mismatch in LinearLayer::calculate");
        }
        std::copy_n(input.data(), cur_batch * input_width, last_input.data());
        curr_batch_size = cur_batch;
        #pragma omp parallel for if(cur_batch >= 8)
        for (size_t b = 0; b < cur_batch; ++b) {
            const float* in_ptr = last_input.data() + b * input_width; // get the current batch
            float* out_ptr = output.data() + b * out_width; // get the current batch associated with the batch size

            multiplyRowMatrix(in_ptr, weights.data(), out_ptr, input_width, out_width); // multiply input with weights then write into output
            for (size_t i = 0; i < out_width; ++i) {
                out_ptr[i] += bias[i]; // add bias and we are done
            }
        }
    }

    void backwards(const float* __restrict error, bool is_last_layer = false) {
        std::fill(delta0.begin(), delta0.end(), 0.f);
        std::fill(d_weights.begin(), d_weights.end(), 0.f);
        std::fill(d_bias.begin(), d_bias.end(), 0.f);
        for (size_t b = 0; b < curr_batch_size; ++b) {
            const float* error_b = error + b * out_width;
            const float* deriv_b = activation_derivative.data() + b * out_width;
            const float* last_b = last_input.data() + b * input_width;
            float* d0_b = delta0.data() + b * input_width;
            for (size_t y = 0; y < out_width; ++y) {
                float delta = is_last_layer ? error_b[y] : error_b[y] * deriv_b[y];
                for (size_t x = 0; x < input_width; ++x) {
                    d0_b[x] += weights[y * input_width + x] * delta; // matrix multiplication
                    d_weights[y * input_width + x] += delta * last_b[x];
                }
                d_bias[y] += delta;
            }
        }
    }

    void updateLayer(const float learning_rate) {
        const float scale = learning_rate / static_cast<float>(curr_batch_size);
        for (size_t i = 0; i < weights.size(); ++i) {
            weights[i] -= scale * d_weights[i];
        }
        for (size_t i = 0; i < bias.size(); ++i) {
            bias[i] -= scale * d_bias[i];
        }
    }

    void setActivationFunction(void (*func)(float* __restrict matrix, float* __restrict out, size_t total_elements)) {
        activation_function = func;
    }

    void applyActivationFunction() {
        activation_function(output.data(), activation_result.data(), curr_batch_size * out_width);
    }

    void setActivationDerivative(void (*func)(float* __restrict matrix, float* __restrict out, size_t total_elements)) {
        activation_func_derivative = func;
    }

    void applyActivationDerivative() {
        activation_func_derivative(output.data(), activation_derivative.data(), curr_batch_size * out_width);
    }
};