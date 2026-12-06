#include <math.h>

#include "alloc.h"
#include "dataset.h"
#include "test.h"

static Dataset make_numbered(size_t n)
{
    Dataset ds;
    CHECK(dataset_init(&ds, n, 2, 1) == NN_OK);
    for (size_t i = 0; i < n; i++) {
        dataset_input(&ds, i)[0] = (double)i;
        dataset_input(&ds, i)[1] = -(double)i;
        dataset_target(&ds, i)[0] = (double)i * 10.0;
    }
    return ds;
}

static void test_init_and_layout(void)
{
    Dataset ds = make_numbered(4);
    CHECK(ds.num_samples == 4 && ds.num_inputs == 2 && ds.num_outputs == 1);
    CHECK(ds.inputs[5] == -2.0);
    CHECK(ds.targets[3] == 30.0);
    dataset_free(&ds);
    CHECK(ds.inputs == NULL && ds.num_samples == 0);
    dataset_free(&ds);
}

static void test_init_rejects_zero_sizes(void)
{
    Dataset ds;
    CHECK(dataset_init(&ds, 0, 2, 1) == NN_ERR_INVALID);
    CHECK(dataset_init(&ds, 3, 0, 1) == NN_ERR_INVALID);
    CHECK(dataset_init(&ds, 3, 2, 0) == NN_ERR_INVALID);
    CHECK(ds.inputs == NULL && ds.targets == NULL);
}

static void test_finite_check(void)
{
    Dataset ds = make_numbered(3);
    CHECK(dataset_all_finite(&ds));
    dataset_input(&ds, 1)[0] = NAN;
    CHECK(!dataset_all_finite(&ds));
    dataset_input(&ds, 1)[0] = 0.0;
    dataset_target(&ds, 2)[0] = INFINITY;
    CHECK(!dataset_all_finite(&ds));
    dataset_free(&ds);
}

static void test_split_sizes_and_contents(void)
{
    Dataset ds = make_numbered(10);
    Dataset tr, va;
    CHECK(dataset_split(&ds, 0.2, 7u, &tr, &va) == NN_OK);
    CHECK(tr.num_samples == 8 && va.num_samples == 2);

    int seen[10] = {0};
    for (size_t i = 0; i < tr.num_samples; i++) {
        size_t id = (size_t)dataset_input(&tr, i)[0];
        seen[id]++;
        CHECK(dataset_input(&tr, i)[1] == -(double)id);
        CHECK(dataset_target(&tr, i)[0] == (double)id * 10.0);
    }
    for (size_t i = 0; i < va.num_samples; i++) {
        seen[(size_t)dataset_input(&va, i)[0]]++;
    }
    for (int k = 0; k < 10; k++) {
        CHECK(seen[k] == 1);
    }
    dataset_free(&tr);
    dataset_free(&va);
    dataset_free(&ds);
}

static void test_split_is_deterministic(void)
{
    Dataset ds = make_numbered(20);
    Dataset tr1, va1, tr2, va2;
    CHECK(dataset_split(&ds, 0.25, 3u, &tr1, &va1) == NN_OK);
    CHECK(dataset_split(&ds, 0.25, 3u, &tr2, &va2) == NN_OK);
    for (size_t i = 0; i < va1.num_samples; i++) {
        CHECK(dataset_input(&va1, i)[0] == dataset_input(&va2, i)[0]);
    }
    dataset_free(&tr1);
    dataset_free(&va1);
    dataset_free(&tr2);
    dataset_free(&va2);
    dataset_free(&ds);
}

static void test_split_rejects_bad_fractions(void)
{
    Dataset ds = make_numbered(4);
    Dataset tr, va;
    CHECK(dataset_split(&ds, 0.0, 1u, &tr, &va) == NN_ERR_INVALID);
    CHECK(dataset_split(&ds, 1.0, 1u, &tr, &va) == NN_ERR_INVALID);
    CHECK(dataset_split(&ds, NAN, 1u, &tr, &va) == NN_ERR_INVALID);
    CHECK(dataset_split(&ds, 0.05, 1u, &tr, &va) == NN_ERR_INVALID);
    CHECK(dataset_split(&ds, 0.95, 1u, &tr, &va) == NN_ERR_INVALID);
    CHECK(tr.inputs == NULL && va.inputs == NULL);
    dataset_free(&ds);
}

static void test_split_allocation_failure(void)
{
    Dataset ds = make_numbered(10);
    int failures = 0;
    for (long n = 0; n < 8; n++) {
        Dataset tr, va;
        nn_alloc_fail_after(n);
        NnStatus s = dataset_split(&ds, 0.3, 1u, &tr, &va);
        nn_alloc_fail_after(-1);
        if (s == NN_ERR_ALLOC) {
            failures++;
            CHECK(tr.inputs == NULL && va.inputs == NULL);
        } else {
            CHECK(s == NN_OK);
            dataset_free(&tr);
            dataset_free(&va);
        }
    }
    CHECK(failures == 5);
    dataset_free(&ds);
}

int main(void)
{
    test_init_and_layout();
    test_init_rejects_zero_sizes();
    test_finite_check();
    test_split_sizes_and_contents();
    test_split_is_deterministic();
    test_split_rejects_bad_fractions();
    test_split_allocation_failure();
    return test_summary("dataset");
}
