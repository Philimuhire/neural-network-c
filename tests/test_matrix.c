#include <stdint.h>

#include "matrix.h"
#include "test.h"

static Matrix make_example(void)
{
    Matrix m;
    NnStatus s = matrix_init(&m, 2, 3);
    CHECK(s == NN_OK);
    double values[] = {1, 2, 3, 4, 5, 6};
    for (size_t k = 0; k < 6; k++) {
        m.data[k] = values[k];
    }
    return m;
}

static void test_init_is_zeroed(void)
{
    Matrix m;
    CHECK(matrix_init(&m, 3, 4) == NN_OK);
    CHECK(m.rows == 3 && m.cols == 4);
    for (size_t k = 0; k < 12; k++) {
        CHECK(m.data[k] == 0.0);
    }
    matrix_free(&m);
}

static void test_init_rejects_zero_dimensions(void)
{
    Matrix m;
    CHECK(matrix_init(&m, 0, 4) == NN_ERR_INVALID);
    CHECK(m.data == NULL && m.rows == 0 && m.cols == 0);
    CHECK(matrix_init(&m, 4, 0) == NN_ERR_INVALID);
    CHECK(m.data == NULL);
}

static void test_init_rejects_size_overflow(void)
{
    Matrix m;
    CHECK(matrix_init(&m, SIZE_MAX / 2, 3) == NN_ERR_INVALID);
    CHECK(m.data == NULL);
}

static void test_free_twice_is_safe(void)
{
    Matrix m;
    CHECK(matrix_init(&m, 2, 2) == NN_OK);
    matrix_free(&m);
    matrix_free(&m);
    CHECK(m.data == NULL && m.rows == 0 && m.cols == 0);
}

static void test_row_major_layout(void)
{
    Matrix m = make_example();
    CHECK(matrix_get(&m, 0, 2) == 3.0);
    CHECK(matrix_get(&m, 1, 0) == 4.0);
    matrix_set(&m, 1, 2, 60.0);
    CHECK(m.data[5] == 60.0);
    matrix_free(&m);
}

static void test_matvec(void)
{
    Matrix m = make_example();
    double x[] = {1, 0, -1};
    double y[2];
    matrix_matvec(&m, x, y);
    CHECK_NEAR(y[0], -2.0, 0.0);
    CHECK_NEAR(y[1], -2.0, 0.0);
    matrix_free(&m);
}

static void test_matvec_transposed(void)
{
    Matrix m = make_example();
    double x[] = {1, 2};
    double y[] = {99, 99, 99};
    matrix_matvec_transposed(&m, x, y);
    CHECK_NEAR(y[0], 9.0, 0.0);
    CHECK_NEAR(y[1], 12.0, 0.0);
    CHECK_NEAR(y[2], 15.0, 0.0);
    matrix_free(&m);
}

static void test_add_outer_accumulates(void)
{
    Matrix m;
    CHECK(matrix_init(&m, 2, 3) == NN_OK);
    double u[] = {1, 2};
    double v[] = {3, 4, 5};
    matrix_add_outer(&m, u, v);
    matrix_add_outer(&m, u, v);
    double expected[] = {6, 8, 10, 12, 16, 20};
    for (size_t k = 0; k < 6; k++) {
        CHECK_NEAR(m.data[k], expected[k], 0.0);
    }
    matrix_free(&m);
}

int main(void)
{
    test_init_is_zeroed();
    test_init_rejects_zero_dimensions();
    test_init_rejects_size_overflow();
    test_free_twice_is_safe();
    test_row_major_layout();
    test_matvec();
    test_matvec_transposed();
    test_add_outer_accumulates();
    return test_summary("matrix");
}
