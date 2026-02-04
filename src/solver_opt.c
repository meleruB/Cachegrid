#include "utils.h"
#include <stdlib.h>
#include <string.h>

#define BLOCK_SIZE 64

void matrix_mult(int N, const double* A, const double* B, double* C) {
    memset(C, 0, N * N * sizeof(double));
    for (int ii = 0; ii < N; ii += BLOCK_SIZE) {
        for (int jj = 0; jj < N; jj += BLOCK_SIZE) {
            for (int kk = 0; kk < N; kk += BLOCK_SIZE) {
                int i_end = (ii + BLOCK_SIZE > N) ? N : ii + BLOCK_SIZE;
                int j_end = (jj + BLOCK_SIZE > N) ? N : jj + BLOCK_SIZE;
                int k_end = (kk + BLOCK_SIZE > N) ? N : kk + BLOCK_SIZE;

                for (int i = ii; i < i_end; i++) {
                    const double* a_row = &A[i * N];
                    for (int j = jj; j < j_end; j++) {
                        double sum = 0.0;
                        for (int k = kk; k < k_end; k++) {
                            sum += a_row[k] * B[k * N + j];
                        }
                        C[i * N + j] += sum;
                    }
                }
            }
        }
    }
}

void matrix_vector_mult(int N, const double* restrict A, const double* restrict x, double* restrict y) {
    for (int i = 0; i < N; i++) {
        double sum0 = 0.0, sum1 = 0.0, sum2 = 0.0, sum3 = 0.0; // unrolling 4
        const double* a_row = &A[i * N];
        int j;
        for (j = 0; j <= N - 4; j += 4) {
            sum0 += a_row[j] * x[j];
            sum1 += a_row[j + 1] * x[j + 1];
            sum2 += a_row[j + 2] * x[j + 2];
            sum3 += a_row[j + 3] * x[j + 3];
        }
        double sum = sum0 + sum1 + sum2 + sum3;
        // Handle remaining elements
        for (; j < N; j++) {
            sum += a_row[j] * x[j];
        }
        y[i] = sum;
    }
}

void transpose(int N, const double* src, double* dst) {
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            dst[j * N + i] = src[i * N + j];
        }
    }
}

double* my_solver(int N, double *A, double *B, double *x_input) {
    double *At = malloc(N * N * sizeof(double));
    double *C = malloc(N * N * sizeof(double));
    double *Ct = malloc(N * N * sizeof(double));
    double *D = malloc(N * N * sizeof(double));
    double *y = malloc(N * sizeof(double));
    double *tempX = malloc(N * sizeof(double));

    transpose(N, A, At);
    matrix_mult(N, B, At, C);
    transpose(N, C, Ct);
    matrix_mult(N, Ct, A, D);
    memcpy(tempX, x_input, N * sizeof(double));

    for (int i = 0; i < N; i++) {
        matrix_vector_mult(N, Ct, tempX, y);
        matrix_vector_mult(N, C, y, tempX);
    }

    matrix_vector_mult(N, D, tempX, y);

    free(At);
    free(C);
    free(Ct);
    free(D);
    free(tempX);

    return y;
}