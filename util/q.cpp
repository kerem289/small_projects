#include "split_data.h"

int main() {
    std::vector<float> data = {1.f,2.f,3.f,4.f,5.f,
                                6.f,7.f,8.f,9.f,10.f};
    std::vector<size_t> y_cols = {0};
    size_t cols = 5;
    size_t rows = 2;

    generate_xy(data, y_cols, 1, rows, cols);
    
    for (int i = 0; i < data.size(); ++i) {
        std::cout << data[i] << "\n";
    }
}