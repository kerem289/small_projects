#include <iostream>
#include <vector>
#include <cstring>
#include <string>
#include <algorithm>
#include <numeric>
#include <random>
#include <cassert>
#include "../util/stb_image.h"
#include "../util/stb_image_write.h"
#include "../util/image_t.h"
#include "../util/utils.h"
#include "conv.h"
#include "../models/read_csv.h"
#include "linear.h"
#include "../util/split_data.h"

// c++ -O3 -march=native -fopenmp conv.cpp ../util/utils.cpp ../models/read_csv.cpp -o main
// ** THIS FILE IS FOR MNIST DATASET. ACCURATELY GUESSES AND COMPLETED TRAINING IN SECONDS

// FUTURE LOOK: GENERATE A CUSTOM CLASS THAT YOU CAN JUST ADD LAYERS. MODEL CLASS
// RUN IT ON GPU
// MAKE A SELF GROWING MODEL
// MAKE IT JUST LIKE BRAIN MODEL
// MAKE YOUR OWN MODEL (EXPERIMENT) (DOING THIS NOW)
int main() {
    std::unordered_map<std::string_view, float> lookup = DEFAULT_LOOKUP;

    const char* filename = "../dataset/mnist_train.csv";
    Dataset dataset = read_file(filename, lookup, 0, 0);

    dataset.cols = 785;
    if (dataset.rows == 0 || dataset.data.size() != dataset.rows * dataset.cols) {
        std::cerr << "Unexpected dataset dimensions: rows=" << dataset.rows
                  << " elements=" << dataset.data.size() << "\n";
        return 1;
    }

    constexpr size_t batch_size = 32;

    std::vector<float> dont = {0};
    divide_data(dataset.data, dont, 255.f, dataset.cols, dataset.rows);

    // Architecture: 28x28x1 -> 26x26x4 -> 24x24x4 -> 12x12x2 -> 10x10x1 (100) -> 80 -> 40 -> 10
    mConv conv0(3, 3, 1, 28, 28, 4, 1, 0, batch_size);
    mConv conv1(3, 3, 4, 26, 26, 4, 1, 0, batch_size);
    mConv conv2(4, 4, 4, 24, 24, 2, 2, 1, batch_size); // stride=2, padding=1 -> Output: 12 x 12 x 2 = 288
    mConv conv3(3, 3, 2, conv2.out_width, conv2.out_height, 1, 1, 0, batch_size); // Output: 10 x 10 x 1 = 100
    LinearLayer layer1(conv3.out_size, 80, batch_size);
    LinearLayer layer2(80, 40, batch_size);
    LinearLayer layer3(40, 10, batch_size);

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

    const size_t train_rows = dataset.rows;

    std::vector<size_t> train_indices(train_rows);
    std::iota(train_indices.begin(), train_indices.end(), 0);

    const size_t epochs = 15;
    const float learning_rate = 0.03f;

    std::vector<float> input_vec(batch_size * 784);
    std::vector<float> actual_data(batch_size * 10, 0.f);
    std::vector<float> probs(batch_size * 10, 0.f);

    for (size_t e = 0; e < epochs; ++e) {

        for (size_t i = 0; i < train_rows; i += batch_size) {
            const size_t cur_batch = std::min(batch_size, train_rows - i);
            std::fill_n(actual_data.data(), cur_batch * 10, 0.f);

            for (size_t b = 0; b < cur_batch; ++b) {
                const size_t row_idx = train_indices[i + b];
                const size_t pos = row_idx * dataset.cols;
                const size_t target_y = static_cast<size_t>(dataset.data[pos]);

                actual_data[b * 10 + target_y] = 1.0f;
                std::copy_n(dataset.data.data() + pos + 1, 784, input_vec.data() + b * 784);
            }

            conv0.calculate(input_vec, cur_batch);
            conv0.applyActivationFunction();
            conv0.applyActivationDerivative();

            conv1.calculate(conv0.activation_result, cur_batch);
            conv1.applyActivationFunction();
            conv1.applyActivationDerivative();

            conv2.calculate(conv1.activation_result, cur_batch);
            conv2.applyActivationFunction();
            conv2.applyActivationDerivative();

            conv3.calculate(conv2.activation_result, cur_batch);
            conv3.applyActivationFunction();
            conv3.applyActivationDerivative();

            layer1.calculate(conv3.activation_result, cur_batch);
            layer1.applyActivationFunction();
            layer1.applyActivationDerivative();

            layer2.calculate(layer1.activation_result, cur_batch);
            layer2.applyActivationFunction();
            layer2.applyActivationDerivative();

            layer3.calculate(layer2.activation_result, cur_batch);

            softmax(layer3.output.data(), probs.data(), cur_batch, 10);

            std::vector<float>error(cur_batch * 10);
            merror(probs.data(), actual_data.data(), error.data(), cur_batch * 10);

            layer3.backwards(error.data(), true);
            layer2.backwards(layer3.delta0.data(), false);
            layer1.backwards(layer2.delta0.data(), false);

            conv3.backwards(layer1.delta0.data(), false);
            conv2.backwards(conv3.delta0.data(), false);
            conv1.backwards(conv2.delta0.data(), false);
            conv0.backwards(conv1.delta0.data(), false);

            layer3.updateLayer(learning_rate);
            layer2.updateLayer(learning_rate);
            layer1.updateLayer(learning_rate);

            conv3.updateLayer(learning_rate);
            conv2.updateLayer(learning_rate);
            conv1.updateLayer(learning_rate);
            conv0.updateLayer(learning_rate);

            if (i % 50000 == 0) {
                for (int j = 0; j < 10; ++j) {
                    std::cout << probs[j] << "-" << actual_data[j] << "\n";
                }
                std::cout << "\n";
            }
        }
    }

    return 0;
}
