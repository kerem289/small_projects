#include <iostream>
#include <vector>
#include <cstring>
#include <string>
#include <algorithm>
#include "memory"
#include "../util/stb_image.h"
#include "../util/stb_image_write.h"
#include "../util/image_t.h"
#include "../util/utils.h"
#include "conv.h"
#include "../models/read_csv.h"
#include "linear.h"

// c++ -O3 -march=native -fopenmp conv.cpp ../util/utils.cpp ../models/read_csv.cpp -o main

int main() {
    std::unordered_map<std::string_view, float> lookup = DEFAULT_LOOKUP;

    const char* filename = "../dataset/mnist_train.csv";
    Dataset dataset = read_file(filename, lookup, 0, 0);

    dataset.cols = 785;
    dataset.rows = 60000;
    std::vector<float> dont = {0};
    divide_data(dataset.data, dont, 255.f, dataset.cols, dataset.rows);

    constexpr size_t batch_size = 50;

    // Pass batch_size to all layer constructors
    mConv conv0(3, 3, 1, 28, 28, 4, 1, 0, batch_size);
    mConv conv1(3, 3, 4, 26, 26, 2, 1, 0, batch_size);
    mConv conv2(4, 4, 2, 24, 24, 1, 2, 1, batch_size); // Output: 12 x 12 x 1 = 144
    mConv conv3(3, 3, 1, 12, 12, 1, 1, 0, batch_size);
    LinearLayer layer1(81, 100, batch_size);
    LinearLayer layer2(100, 50, batch_size);
    LinearLayer layer3(50, 10, batch_size);

    conv0.setActivationFunction(mReLU);
    conv0.setActivationDerivative(deriv_mReLU);

    conv1.setActivationFunction(mReLU);
    conv1.setActivationDerivative(deriv_mReLU);

    conv2.setActivationFunction(mReLU);
    conv2.setActivationDerivative(deriv_mReLU);

    conv3.setActivationFunction(mReLU);
    conv3.setActivationDerivative(deriv_mReLU);

    layer1.setActivationFunction(mReLU);
    layer1.setActivationDerivative(deriv_mReLU);

    layer2.setActivationFunction(mReLU);
    layer2.setActivationDerivative(deriv_mReLU);

    size_t epochs = 10000;
    float learning_rate = 0.001f;

    // Pre-allocate batch buffers ONCE outside the loop (avoids millions of heap allocations!)
    std::vector<float> input_vec(batch_size * 784);
    std::vector<float> actual_data(batch_size * 10, 0.f);

    std::cout << "starting\n";
    for (size_t e = 0; e < epochs; ++e) {
        for (size_t i = 0; i < dataset.rows; i += batch_size) {
            std::fill(actual_data.begin(), actual_data.end(), 0.f);

            for (size_t b = 0; b < batch_size; ++b) {
                size_t pos = (i + b) * dataset.cols;
                size_t target_y = static_cast<size_t>(dataset.data[pos]);

                actual_data[b * 10 + target_y] = 1.0f;

                std::copy_n(dataset.data.data() + pos + 1, 784, input_vec.data() + b * 784);
            }

            conv0.calculate(input_vec, batch_size);
            conv0.applyActivationFunction();
            conv0.applyActivationDerivative();

            conv1.calculate(conv0.activation_result, batch_size);
            conv1.applyActivationFunction();
            conv1.applyActivationDerivative();

            conv2.calculate(conv1.activation_result, batch_size);
            conv2.applyActivationFunction();
            conv2.applyActivationDerivative();

            conv3.calculate(conv2.activation_result, batch_size);
            conv3.applyActivationFunction();
            conv3.applyActivationDerivative();

            layer1.calculate(conv3.activation_result, batch_size);
            layer1.applyActivationFunction();
            layer1.applyActivationDerivative();

            layer2.calculate(layer1.activation_result, batch_size);
            layer2.applyActivationFunction();
            layer2.applyActivationDerivative();

            layer3.calculate(layer2.activation_result, batch_size);

            std::vector<float> error = merror(layer3.output.data(), actual_data.data(), layer3.out_width * batch_size);

            // 3. Backward Pass (note the 's' in backwards!)
            layer3.backwards(error.data(), true);
            layer2.backwards(layer3.delta0.data(), false);
            layer1.backwards(layer2.delta0.data(), false);

            conv3.backwards(layer1.delta0.data(), false);
            conv2.backwards(conv3.delta0.data(), false);
            conv1.backwards(conv2.delta0.data(), false);
            conv0.backwards(conv1.delta0.data(), false);

            // 4. Update Weights
            layer3.updateLayer(learning_rate);
            layer2.updateLayer(learning_rate);
            layer1.updateLayer(learning_rate);

            conv3.updateLayer(learning_rate);
            conv2.updateLayer(learning_rate);
            conv1.updateLayer(learning_rate);
            conv0.updateLayer(learning_rate);

            // Print progress every 100 batches (5,000 images)
            if (i % 5000 == 0) {
                std::cout << "Epoch " << e << " | Sample " << i << ":\n";
                for (int q = 0; q < 10; ++q) {
                    std::cout << layer3.output[q] << " - " << actual_data[q] << "\n";
                }
                std::cout << "\n";
            }

            if (i % 800 == 0) {
                learning_rate -= 0.00000001f;
                if (learning_rate < 0.00001f) {
                    learning_rate = 0.00001f;
                }
            }
        }
    }

    return 0;
}
