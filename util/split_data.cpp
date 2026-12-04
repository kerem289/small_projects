#include "split_data.h"


// ** y_cols is in ascending order guaranteed
// ** y_cols is the y values every column
void generate_xy(std::vector<float>& data, std::vector<size_t>& y_cols, size_t batch_size, size_t rows, size_t cols) {
    if (y_cols.empty()) {
        throw std::invalid_argument("could not map the file");
    }

    std::vector<float> train_x(rows * (cols - y_cols.size()));
    std::vector<float> train_y(rows * y_cols.size());

    size_t total_ratio = static_cast<size_t>(rows * cols / batch_size); // copy first this much elements
    size_t x_ratio = train_x.size() / batch_size;
    size_t y_ratio = train_y.size() / batch_size;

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

    float* __restrict x_pointer = train_x.data();
    float* __restrict y_pointer = train_y.data();
    float* __restrict data_pointer = data.data();
    for (size_t i = 0; i < batch_size; ++i) {
        std::copy_n(x_pointer, x_ratio, data_pointer);
        std::copy_n(y_pointer, y_ratio, data_pointer + x_ratio);
        x_pointer += x_ratio;
        y_pointer += y_ratio;
        data_pointer += total_ratio;
    }
}