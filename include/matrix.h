#ifndef NN_MATRIX_H
#define NN_MATRIX_H

#include <stddef.h>

#include "status.h"

typedef struct {
    size_t rows;
    size_t cols;
    double *data;
} Matrix;

NnStatus matrix_init(Matrix *m, size_t rows, size_t cols);
void matrix_free(Matrix *m);

double matrix_get(const Matrix *m, size_t i, size_t j);
void matrix_set(Matrix *m, size_t i, size_t j, double value);

void matrix_matvec(const Matrix *m, const double *x, double *y);
void matrix_matvec_transposed(const Matrix *m, const double *x, double *y);
void matrix_add_outer(Matrix *m, const double *u, const double *v);

#endif
