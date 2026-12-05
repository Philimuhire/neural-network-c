#include "matrix.h"

#include "alloc.h"

#include <assert.h>
#include <stdint.h>
#include <stdlib.h>

NnStatus matrix_init(Matrix *m, size_t rows, size_t cols)
{
    m->rows = 0;
    m->cols = 0;
    m->data = NULL;

    if (rows == 0 || cols == 0) {
        return NN_ERR_INVALID;
    }
    if (rows > SIZE_MAX / cols) {
        return NN_ERR_INVALID;
    }

    double *data = nn_calloc(rows * cols, sizeof *data);
    if (data == NULL) {
        return NN_ERR_ALLOC;
    }
    m->rows = rows;
    m->cols = cols;
    m->data = data;
    return NN_OK;
}

void matrix_free(Matrix *m)
{
    free(m->data);
    m->data = NULL;
    m->rows = 0;
    m->cols = 0;
}

double matrix_get(const Matrix *m, size_t i, size_t j)
{
    assert(i < m->rows && j < m->cols);
    return m->data[i * m->cols + j];
}

void matrix_set(Matrix *m, size_t i, size_t j, double value)
{
    assert(i < m->rows && j < m->cols);
    m->data[i * m->cols + j] = value;
}

void matrix_matvec(const Matrix *m, const double *x, double *y)
{
    for (size_t i = 0; i < m->rows; i++) {
        const double *row = &m->data[i * m->cols];
        double sum = 0.0;
        for (size_t j = 0; j < m->cols; j++) {
            sum += row[j] * x[j];
        }
        y[i] = sum;
    }
}

void matrix_matvec_transposed(const Matrix *m, const double *x, double *y)
{
    for (size_t j = 0; j < m->cols; j++) {
        y[j] = 0.0;
    }
    for (size_t i = 0; i < m->rows; i++) {
        const double *row = &m->data[i * m->cols];
        for (size_t j = 0; j < m->cols; j++) {
            y[j] += row[j] * x[i];
        }
    }
}

void matrix_add_outer(Matrix *m, const double *u, const double *v)
{
    for (size_t i = 0; i < m->rows; i++) {
        double *row = &m->data[i * m->cols];
        for (size_t j = 0; j < m->cols; j++) {
            row[j] += u[i] * v[j];
        }
    }
}
