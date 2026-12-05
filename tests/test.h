#ifndef NN_TEST_H
#define NN_TEST_H

#include <math.h>
#include <stdio.h>

static int test_failures = 0;

#define CHECK(cond)                                                          \
    do {                                                                     \
        if (!(cond)) {                                                       \
            fprintf(stderr, "%s:%d: CHECK failed: %s\n",                     \
                    __FILE__, __LINE__, #cond);                              \
            test_failures++;                                                 \
        }                                                                    \
    } while (0)

#define CHECK_NEAR(actual, expected, tol)                                    \
    do {                                                                     \
        double a_ = (actual), e_ = (expected);                               \
        if (!(fabs(a_ - e_) <= (tol))) {                                     \
            fprintf(stderr, "%s:%d: CHECK_NEAR failed: %s = %.17g, "         \
                    "expected %.17g (tol %g)\n",                             \
                    __FILE__, __LINE__, #actual, a_, e_, (double)(tol));     \
            test_failures++;                                                 \
        }                                                                    \
    } while (0)

static int test_summary(const char *suite)
{
    if (test_failures == 0) {
        printf("PASS %s\n", suite);
        return 0;
    }
    printf("FAIL %s (%d failed checks)\n", suite, test_failures);
    return 1;
}

#endif
