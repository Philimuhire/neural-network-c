#include "activation.h"
#include "test.h"

static double apply_one(Activation act, double z)
{
    double a;
    activation_apply(act, &z, &a, 1);
    return a;
}

static void test_known_values(void)
{
    CHECK_NEAR(apply_one(ACT_SIGMOID, 0.0), 0.5, 0.0);
    CHECK_NEAR(apply_one(ACT_SIGMOID, 2.0), 0.8807970779778823, 1e-15);
    CHECK_NEAR(apply_one(ACT_SIGMOID, -2.0), 0.11920292202211755, 1e-15);
    CHECK_NEAR(apply_one(ACT_TANH, 0.5), 0.46211715726000974, 1e-15);
    CHECK_NEAR(apply_one(ACT_RELU, -3.0), 0.0, 0.0);
    CHECK_NEAR(apply_one(ACT_RELU, 3.0), 3.0, 0.0);
    CHECK_NEAR(apply_one(ACT_LINEAR, -7.5), -7.5, 0.0);
}

static void test_sigmoid_extreme_inputs(void)
{
    CHECK_NEAR(apply_one(ACT_SIGMOID, 1000.0), 1.0, 0.0);
    CHECK_NEAR(apply_one(ACT_SIGMOID, -1000.0), 0.0, 0.0);
    CHECK_NEAR(apply_one(ACT_TANH, 1000.0), 1.0, 0.0);
    CHECK_NEAR(apply_one(ACT_TANH, -1000.0), -1.0, 0.0);
}

static void test_sigmoid_symmetry(void)
{
    for (double z = -10.0; z <= 10.0; z += 0.5) {
        CHECK_NEAR(apply_one(ACT_SIGMOID, -z), 1.0 - apply_one(ACT_SIGMOID, z), 1e-15);
    }
}

static void test_softmax_known_values(void)
{
    double z[] = {1.0, 2.0, 3.0};
    double a[3];
    activation_apply(ACT_SOFTMAX, z, a, 3);
    CHECK_NEAR(a[0], 0.09003057317038046, 1e-15);
    CHECK_NEAR(a[1], 0.24472847105479764, 1e-15);
    CHECK_NEAR(a[2], 0.6652409557748218, 1e-15);
}

static void test_softmax_large_inputs_do_not_overflow(void)
{
    double z[] = {1000.0, 1000.0, -1000.0};
    double a[3];
    activation_apply(ACT_SOFTMAX, z, a, 3);
    CHECK_NEAR(a[0], 0.5, 1e-15);
    CHECK_NEAR(a[1], 0.5, 1e-15);
    CHECK_NEAR(a[2], 0.0, 1e-15);
}

static void test_softmax_sums_to_one(void)
{
    double z[] = {-3.2, 0.0, 4.1, 2.2, -0.7};
    double a[5];
    activation_apply(ACT_SOFTMAX, z, a, 5);
    double sum = 0.0;
    for (int i = 0; i < 5; i++) {
        CHECK(a[i] > 0.0);
        sum += a[i];
    }
    CHECK_NEAR(sum, 1.0, 1e-15);
}

static void test_derivatives_match_finite_differences(void)
{
    const Activation acts[] = {ACT_LINEAR, ACT_SIGMOID, ACT_TANH, ACT_RELU};
    const double points[] = {-2.0, -0.5, 0.3, 1.7};
    const double h = 1e-5;
    for (int k = 0; k < 4; k++) {
        for (int p = 0; p < 4; p++) {
            double z = points[p];
            double numeric = (apply_one(acts[k], z + h) - apply_one(acts[k], z - h)) / (2.0 * h);
            double analytic = activation_derivative_from_output(acts[k], apply_one(acts[k], z));
            CHECK_NEAR(analytic, numeric, 1e-9);
        }
    }
}

static void test_is_valid(void)
{
    CHECK(activation_is_valid(ACT_RELU));
    CHECK(activation_is_valid(ACT_SOFTMAX));
    CHECK(!activation_is_valid((Activation)99));
}

int main(void)
{
    test_known_values();
    test_sigmoid_extreme_inputs();
    test_sigmoid_symmetry();
    test_softmax_known_values();
    test_softmax_large_inputs_do_not_overflow();
    test_softmax_sums_to_one();
    test_derivatives_match_finite_differences();
    test_is_valid();
    return test_summary("activation");
}
