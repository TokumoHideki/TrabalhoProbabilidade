public class MatrixMultiplication {
    public static void matrixMult(int n, int[][] a, int[][] b, int[][] result) {
        for (int i = 0; i < n; i++) {
            for (int k = 0; k < n; k++) {
                for (int j = 0; j < n; j++) {
                    result[i][j] += a[i][k] * b[k][j];
                }
            }
        }
    }


    public static void main(String[] args) {
        int n = 512;
        int[][] a = new int[n][n];
        int[][] b = new int[n][n];
        int[][] result = new int[n][n];


            for (int i = 0; i < n; i++) {
            for (int j = 0; j < n; j++) {
                a[i][j] = 1;
                b[i][j] = 1;
            }
        }


        long start = System.nanoTime();
        matrixMult(n, a, b, result);
        long end = System.nanoTime();
        double duration = (end - start) / 1e9;
        System.out.printf("%.5f\n", duration);
    }
}
