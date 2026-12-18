#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

float MSE(const float* __restrict pred, const float* __restrict actual, size_t size) {
    float error = 0.f;

    for (size_t i = 0; i < size; ++i) {
        error += std::pow((pred[i] - actual[i]), 2);
    }

    return error;
}

float MSE_deriv(const float* __restrict pred, const float* __restrict actual, float* __restrict ret, size_t size) {
    float sum = 0.0f;
    double scale = 2.0 / static_cast<float>(size);

    for (size_t i = 0; i < size; ++i) {
        grad[i] = scale * (pred[i] - actual[i]);
    }
    return grad;
}

float cross_entropy(const float* __restrict probs, const float* __restrict actual, size_t size) {
    float loss = 0.f;
    for (size_t i = 0; i < size; ++i) {
        if (actual[i] > 0.0f) {
            loss -= actual[i] * std::log(std::max(probs[i], 1e-7f));
        }
    }
    return loss;
}

std::vector<float> merror(const float* __restrict pred, const float* __restrict actual, size_t size) {
    std::vector<float> err(size);
    // set this to be scale invariant
    for (size_t i = 0; i < size; ++i) {
        //err[i] = std::pow((pred[i] - actual[i]), 2);
        err[i] = pred[i] - actual[i];
    }

    return err;
}