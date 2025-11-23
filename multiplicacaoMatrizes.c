#include <stdio.h>
#include <stdlib.h>
#include <time.h>


void matrix_mult(int n, int **a, int **b, int **result) {
    for (int i = 0; i < n; i++) {
        for (int k = 0; k < n; k++) {
            for (int j = 0; j < n; j++) {
                result[i][j] += a[i][k] * b[k][j];
            }
        }
    }
}


int main() {
    int n = 512;
    int **a, **b, **result;


    a = (int **)malloc(n * sizeof(int *));
    b = (int **)malloc(n * sizeof(int *));
    result = (int **)malloc(n * sizeof(int *));
    for (int i = 0; i < n; i++) {
        a[i] = (int *)malloc(n * sizeof(int));
        b[i] = (int *)malloc(n * sizeof(int));
        result[i] = (int *)calloc(n, sizeof(int)); // Inicializa com 0
    }


    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            a[i][j] = 1;
            b[i][j] = 1;
        }
    }


    clock_t start = clock();
    matrix_mult(n, a, b, result);
    double time_spent = (double)(clock() - start) / CLOCKS_PER_SEC;
    printf("%.5f\n", time_spent);


    for (int i = 0; i < n; i++) {
        free(a[i]);
        free(b[i]);
        free(result[i]);
    }
    free(a);
    free(b);
    free(result);


    return 0;
}
