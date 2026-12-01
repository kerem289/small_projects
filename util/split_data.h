#pragma once

#include <algorithm>
#include <iostream>
#include <vector>
#include <cstring>
#include "memory"
#include <stdexcept>

void generate_xy(std::vector<float>& data, std::vector<size_t>& y_cols, size_t batch_size, size_t rows, size_t cols);