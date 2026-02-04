#include "utils.h"

#include <stdlib.h>
#include <string.h>

void transpose(int N, double* src, double* dst) {
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            dst[j * N + i] = src[i * N + j];
        }
    }
}

void matrix_mult(int N, double* A, double* B, double* C) {
    memset(C, 0, N * N * sizeof(double));
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            for (int k = 0; k < N; k++) {
                C[i * N + j] += A[i * N + k] * B[k * N + j];
            }
        }
    }
}

void matrix_vector_mult(int N, double* A, double* x, double* y) {
    memset(y, 0, N * sizeof(double));
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            y[i] += A[i * N + j] * x[j];
        }
    }
}

double* my_solver(int N, double *A, double *B, double *x) {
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

    memcpy(tempX, x, N * sizeof(double));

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
