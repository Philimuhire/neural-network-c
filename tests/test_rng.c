#include "rng.h"
#include "test.h"

static void test_matches_reference_output(void)
{
    const uint32_t expected[] = {0xa15c02b7u, 0x7b47f409u, 0xba1d3330u,
                                 0x83d2f293u, 0xbfa4784bu, 0xcbed606eu};
    Rng rng;
    rng_seed(&rng, 42u);
    for (int i = 0; i < 6; i++) {
        CHECK(rng_next_u32(&rng) == expected[i]);
    }
}

static void test_same_seed_same_sequence(void)
{
    Rng a, b;
    rng_seed(&a, 7u);
    rng_seed(&b, 7u);
    for (int i = 0; i < 1000; i++) {
        CHECK(rng_next_u32(&a) == rng_next_u32(&b));
    }
}

static void test_different_seeds_differ(void)
{
    Rng a, b;
    rng_seed(&a, 1u);
    rng_seed(&b, 2u);
    int same = 0;
    for (int i = 0; i < 100; i++) {
        if (rng_next_u32(&a) == rng_next_u32(&b)) {
            same++;
        }
    }
    CHECK(same < 5);
}

static void test_uniform_range_and_mean(void)
{
    Rng rng;
    rng_seed(&rng, 123u);
    const int n = 100000;
    double sum = 0.0;
    for (int i = 0; i < n; i++) {
        double u = rng_uniform(&rng);
        CHECK(u >= 0.0 && u < 1.0);
        sum += u;
    }
    CHECK_NEAR(sum / n, 0.5, 0.01);
}

static void test_normal_mean_and_variance(void)
{
    Rng rng;
    rng_seed(&rng, 99u);
    const int n = 100000;
    double sum = 0.0, sum_sq = 0.0;
    for (int i = 0; i < n; i++) {
        double z = rng_normal(&rng);
        CHECK(isfinite(z));
        sum += z;
        sum_sq += z * z;
    }
    double mean = sum / n;
    CHECK_NEAR(mean, 0.0, 0.02);
    CHECK_NEAR(sum_sq / n - mean * mean, 1.0, 0.03);
}

int main(void)
{
    test_matches_reference_output();
    test_same_seed_same_sequence();
    test_different_seeds_differ();
    test_uniform_range_and_mean();
    test_normal_mean_and_variance();
    return test_summary("rng");
}
