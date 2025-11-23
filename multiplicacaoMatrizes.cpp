#include <iostream>
#include <vector>
#include <chrono>


void matrix_mult(int n, const std::vector<std::vector<int>>& a,
                 const std::vector<std::vector<int>>& b,
                 std::vector<std::vector<int>>& result) {
    for (int i = 0; i < n; ++i) {
        for (int k = 0; k < n; ++k) {
            for (int j = 0; j < n; ++j) {
                result[i][j] += a[i][k] * b[k][j];
            }
        }
    }
}


int main() {
    int n = 512;
    std::vector<std::vector<int>> a(n, std::vector<int>(n, 1));    	   	
    std::vector<std::vector<int>> b(n, std::vector<int>(n, 1));
    std::vector<std::vector<int>> result(n, std::vector<int>(n, 0));


    auto start = std::chrono::high_resolution_clock::now();
    matrix_mult(n, a, b, result);
    auto end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> duration = end - start;
    std::cout << duration.count() << std::endl;


    return 0;
}
