#include <string.h>

#include "alloc.h"
#include "dataset.h"
#include "test.h"

#define TMP_PATH "build/csv_test.csv"

static void write_file(const char *contents)
{
    FILE *f = fopen(TMP_PATH, "w");
    CHECK(f != NULL);
    if (f != NULL) {
        fputs(contents, f);
        fclose(f);
    }
}

static NnStatus load(const char *contents, Dataset *ds, size_t *bad_line)
{
    write_file(contents);
    return dataset_load_csv(ds, TMP_PATH, bad_line);
}

static void expect_format_error(const char *contents, size_t expected_line)
{
    Dataset ds;
    size_t bad_line;
    CHECK(load(contents, &ds, &bad_line) == NN_ERR_FORMAT);
    CHECK(bad_line == expected_line);
    CHECK(ds.inputs == NULL && ds.num_samples == 0);
}

static void test_valid_file(void)
{
    Dataset ds;
    size_t bad_line;
    CHECK(load("x0,x1,y0,y1\n1.5,-2,0,1\n3e2,0.25,1,0\n", &ds, &bad_line) == NN_OK);
    CHECK(ds.num_samples == 2 && ds.num_inputs == 2 && ds.num_outputs == 2);
    CHECK(dataset_input(&ds, 0)[0] == 1.5 && dataset_input(&ds, 0)[1] == -2.0);
    CHECK(dataset_target(&ds, 0)[1] == 1.0);
    CHECK(dataset_input(&ds, 1)[0] == 300.0);
    CHECK(dataset_target(&ds, 1)[0] == 1.0);
    dataset_free(&ds);
}

static void test_crlf_and_blank_lines_are_accepted(void)
{
    Dataset ds;
    size_t bad_line;
    CHECK(load("x0,y0\r\n1,2\r\n\r\n3,4\r\n\n", &ds, &bad_line) == NN_OK);
    CHECK(ds.num_samples == 2);
    CHECK(dataset_target(&ds, 1)[0] == 4.0);
    dataset_free(&ds);
}

static void test_values_round_trip_exactly(void)
{
    Dataset ds;
    size_t bad_line;
    CHECK(load("x0,y0\n0.10000000000000001,-1.7976931348623157e308\n", &ds, &bad_line) ==
          NN_OK);
    CHECK(dataset_input(&ds, 0)[0] == 0.1);
    CHECK(dataset_target(&ds, 0)[0] == -1.7976931348623157e308);
    dataset_free(&ds);
}

static void test_bad_headers(void)
{
    expect_format_error("", 1);
    expect_format_error("x0,x1\n1,2\n", 1);
    expect_format_error("y0\n1\n", 1);
    expect_format_error("x1,y0\n1,2\n", 1);
    expect_format_error("x0,y0,x1\n1,2,3\n", 1);
    expect_format_error("x0,,y0\n1,2,3\n", 1);
    expect_format_error("x0, y0\n1,2\n", 1);
    expect_format_error("x00,y0\n1,2\n", 1);
}

static void test_bad_rows(void)
{
    expect_format_error("x0,y0\n", 2);
    expect_format_error("x0,y0\n1,2\n3\n", 3);
    expect_format_error("x0,y0\n1,2,3\n", 2);
    expect_format_error("x0,y0\n1,abc\n", 2);
    expect_format_error("x0,y0\n1,2abc\n", 2);
    expect_format_error("x0,y0\n1,\n", 2);
    expect_format_error("x0,y0\n,1\n", 2);
    expect_format_error("x0,y0\n1,2 \n", 2);
    expect_format_error("x0,y0\n1,nan\n", 2);
    expect_format_error("x0,y0\ninf,1\n", 2);
    expect_format_error("x0,y0\n1e999,1\n", 2);
}

static void test_overlong_line_is_rejected(void)
{
    static char contents[6000];
    strcpy(contents, "x0,y0\n1,");
    size_t len = strlen(contents);
    memset(contents + len, '0', 5000);
    strcpy(contents + len + 5000, "\n");
    expect_format_error(contents, 2);
}

static void test_missing_file(void)
{
    Dataset ds;
    size_t bad_line;
    CHECK(dataset_load_csv(&ds, "build/does-not-exist.csv", &bad_line) == NN_ERR_IO);
    CHECK(ds.inputs == NULL);
}

static void test_many_rows_and_allocation_failure(void)
{
    FILE *f = fopen(TMP_PATH, "w");
    CHECK(f != NULL);
    if (f == NULL) {
        return;
    }
    fputs("x0,y0\n", f);
    for (int i = 0; i < 3000; i++) {
        fprintf(f, "%d,%d\n", i, 2 * i);
    }
    fclose(f);

    Dataset ds;
    size_t bad_line;
    CHECK(dataset_load_csv(&ds, TMP_PATH, &bad_line) == NN_OK);
    CHECK(ds.num_samples == 3000);
    CHECK(dataset_target(&ds, 2999)[0] == 5998.0);
    dataset_free(&ds);

    int failures = 0;
    for (long n = 0; n < 10; n++) {
        nn_alloc_fail_after(n);
        NnStatus s = dataset_load_csv(&ds, TMP_PATH, &bad_line);
        nn_alloc_fail_after(-1);
        if (s == NN_ERR_ALLOC) {
            failures++;
            CHECK(ds.inputs == NULL);
        } else {
            CHECK(s == NN_OK);
            dataset_free(&ds);
        }
    }
    CHECK(failures == 6);
}

int main(void)
{
    test_valid_file();
    test_crlf_and_blank_lines_are_accepted();
    test_values_round_trip_exactly();
    test_bad_headers();
    test_bad_rows();
    test_overlong_line_is_rejected();
    test_missing_file();
    test_many_rows_and_allocation_failure();
    remove(TMP_PATH);
    return test_summary("csv");
}
