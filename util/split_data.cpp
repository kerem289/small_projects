#include "split_data.h"


// ** y_cols is in ascending order guaranteed
void generate_xy(std::vector<float>& data, std::vector<size_t>& y_cols, size_t batch_size, size_t rows, size_t cols) {
    if (y_cols.empty()) {
        throw std::invalid_argument("could not map the file");
    }

    std::vector<float> train_x(rows * (cols - y_cols.size()));
    std::vector<float> train_y(rows * y_cols.size());

    size_t val = 0;
    size_t y_counter = 0;
    size_t x_counter = 0;

    for (size_t y = 0; y < rows; ++y) {
        for (size_t x = 0; x < cols; ++x) {
            if (val < y_cols.size() && y_cols[val] == x) {
                train_y[y_counter] = data[y * cols + x];
                ++y_counter;
                ++val;
            } else {
                train_x[x_counter] = data[y * cols + x];
                ++x_counter;
            }
        }
        val = 0;
    }

    std::copy_n(train_x.data(), train_x.size(), data.data());
    std::copy_n(train_y.data(), train_y.size(), data.data() + train_x.size());
}