#include "split_data.h"

int main() {
    std::vector<float> data = {1.f,2.f,3.f,4.f,5.f,
                                6.f,7.f,8.f,9.f,10.f,
                                11.f, 12.f, 13.f, 14.f, 15.f,
                                16.f, 17.f, 18.f, 19.f, 20.f};
    std::vector<size_t> y_cols = {1};
    size_t cols = 5;
    size_t rows = 4;

    generate_xy(data, y_cols, 1, rows, cols);
    
    for (int i = 0; i < data.size(); ++i) {
        std::cout << data[i] << "\n";
    }
}