import time


def matrix_mult(n, a, b, result):
    for i in range(n):
        for k in range(n):
            for j in range(n):
                result[i][j] += a[i][k] * b[k][j]


n = 512
a = [[1 for _ in range(n)] for _ in range(n)]
b = [[1 for _ in range(n)] for _ in range(n)]
result = [[0 for _ in range(n)] for _ in range(n)]


start = time.time()
matrix_mult(n, a, b, result)
print(f"{time.time() - start:.5f}")