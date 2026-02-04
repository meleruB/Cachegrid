#include <stdlib.h>
#include <string.h>
#include "cblas.h"

double* my_solver(int N, const double *A, const double *B, const double *x) {
    double *C, *At, *Ct, *D, *xtmp, *y;
    int i;

    C = malloc(N * N * sizeof(*C));
    At = malloc(N * N * sizeof(*At));
    Ct = malloc(N * N * sizeof(*Ct));
    D = malloc(N * N * sizeof(*D));
    xtmp = malloc(N * sizeof(*xtmp));
    y = malloc(N * sizeof(*y));

    if (!C || !At || !Ct || !D || !xtmp || !y) {
        free(C); free(At); free(Ct); free(D); free(xtmp); free(y);
        return NULL;
    }

    for (i = 0; i < N; i++)
        for (int j = 0; j < N; j++)
            ((double*)At)[j * N + i] = A[i * N + j];

    memcpy(C, B, N * N * sizeof(*C));
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, N, N, N, 1.0, B, N, A, N, 0.0, C, N);

    for (i = 0; i < N; i++)
        for (int j = 0; j < N; j++)
            ((double*)Ct)[j * N + i] = C[i * N + j];

    memcpy(D, Ct, N * N * sizeof(*D));
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, N, N, N, 1.0, Ct, N, A, N, 0.0, D, N);

    memcpy(xtmp, x, N * sizeof(*xtmp));
    for (i = 0; i < N; i++) {
        cblas_dgemv(CblasRowMajor, CblasNoTrans, N, N, 1.0, Ct, N, xtmp, 1, 0.0, y, 1);
        cblas_dgemv(CblasRowMajor, CblasNoTrans, N, N, 1.0, C, N, y, 1, 0.0, xtmp, 1);
    }

    cblas_dgemv(CblasRowMajor, CblasNoTrans, N, N, 1.0, D, N, xtmp, 1, 0.0, y, 1);

    free(C); free(At); free(Ct); free(D); free(xtmp);
    return y;
}