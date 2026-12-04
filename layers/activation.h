#pragma once

#include <algorithm>
#include <cstddef>
#include <cmath>
#include <cstring>

inline void ReLU(float* __restrict matrix, float* __restrict out, size_t total_elements) {
    for (size_t i = 0; i < total_elements; ++i) {
        out[i] = (matrix[i] > 0.0f) ? matrix[i] : 0.f;
    }
}

inline void deriv_ReLU(float* __restrict matrix, float* __restrict out, size_t total_elements) {
    for (size_t i = 0; i < total_elements; ++i) {
        out[i] = (matrix[i] > 0.0f) ? 1 : 0.f;
    }
}

inline void mReLU(float* __restrict matrix, float* __restrict out, size_t total_elements) {
    for (size_t i = 0; i < total_elements; ++i) {
        out[i] = (matrix[i] > 0.0f) ? matrix[i] : 0.1f * matrix[i];
    }
}

inline void deriv_mReLU(float* __restrict matrix, float* __restrict out, size_t total_elements) {
    for (size_t i = 0; i < total_elements; ++i) {
        out[i] = (matrix[i] > 0.0f) ? 1.0f : 0.1f;
    }
}

inline void cosa(float* __restrict matrix, float* __restrict out, size_t total_elements) {
    for (size_t i = 0; i < total_elements; ++i) {     
        out[i] = 0.7081 * matrix[i] + 0.2929 * std::cos(matrix[i]);
    }
}

inline void deriv_cosa(float* __restrict matrix, float* __restrict out, size_t total_elements) {
    for (size_t i = 0; i < total_elements; ++i) {
        out[i] = 0.7081f + (0.7071f * std::sin(matrix[i])) - std::sin(matrix[i]);
    }
}

inline void improved_cosa(float* __restrict matrix, float* __restrict out, size_t total_elements) {
    for (size_t i = 0; i < total_elements; ++i) {
        out[i] = matrix[i] - 0.1 * std::cos(matrix[i]);
    }
}

inline void improved_deriv_cosa(float* __restrict matrix, float* __restrict out, size_t total_elements) {
    for (size_t i = 0; i < total_elements; ++i) {
        out[i] = 1 + 0.1 * std::sin(matrix[i]);
    }
}

inline void sigmoid(float* __restrict matrix, float* __restrict out, size_t total_elements) {
    for (size_t i = 0; i < total_elements; ++i) {
        // Clamp to [-80, 80] so std::exp(-x) NEVER overflows to inf/nan!
        const float x = std::clamp(matrix[i], -80.0f, 80.0f);
        out[i] = 1.0f / (1.0f + std::exp(-x));
    }
}

inline void deriv_sigmoid(float* __restrict matrix, float* __restrict out, size_t total_elements) {
    for (size_t i = 0; i < total_elements; ++i) {
        const float x = std::clamp(matrix[i], -80.0f, 80.0f);
        const float s = 1.0f / (1.0f + std::exp(-x));
        out[i] = s * (1.0f - s);
    }
}

inline void softmax(const float* __restrict logits, float* __restrict out, size_t batch_size, size_t num_classes) {
    for (size_t b = 0; b < batch_size; ++b) {
        const float* in_b = logits + b * num_classes;
        float* out_b = out + b * num_classes;
        float max_val = in_b[0];
        for (size_t c = 1; c < num_classes; ++c) {
            max_val = std::max(max_val, in_b[c]);
        }
        float sum = 0.0f;
        for (size_t c = 0; c < num_classes; ++c) {
            out_b[c] = std::exp(in_b[c] - max_val);
            sum += out_b[c];
        }
        const float inv_sum = 1.0f / sum;
        for (size_t c = 0; c < num_classes; ++c) {
            out_b[c] *= inv_sum;
        }
    }
}
//#pragma omp simd
