#include "loss.h"
#include "test.h"

static void test_known_values(void)
{
    CHECK_NEAR(loss_value(LOSS_MSE, (double[]){0.5, 1.0}, (double[]){0.0, 1.0}, 2), 0.125, 1e-15);
    CHECK_NEAR(loss_value(LOSS_BCE, (double[]){0.8}, (double[]){1.0}, 1), 0.2231435513142097,
               1e-15);
    CHECK_NEAR(loss_value(LOSS_BCE, (double[]){0.8, 0.3}, (double[]){1.0, 0.0}, 2),
               0.2899092476264711, 1e-15);
    CHECK_NEAR(loss_value(LOSS_CCE, (double[]){0.2, 0.7, 0.1}, (double[]){0.0, 1.0, 0.0}, 3),
               0.35667494393873245, 1e-15);
}

static void test_perfect_predictions_give_zero(void)
{
    CHECK_NEAR(loss_value(LOSS_MSE, (double[]){0.3}, (double[]){0.3}, 1), 0.0, 0.0);
    CHECK_NEAR(loss_value(LOSS_BCE, (double[]){1.0, 0.0}, (double[]){1.0, 0.0}, 2), 0.0, 1e-14);
    CHECK_NEAR(loss_value(LOSS_CCE, (double[]){0.0, 1.0}, (double[]){0.0, 1.0}, 2), 0.0, 0.0);
}

static void test_log_of_zero_is_finite(void)
{
    double bce = loss_value(LOSS_BCE, (double[]){0.0}, (double[]){1.0}, 1);
    double cce = loss_value(LOSS_CCE, (double[]){1.0, 0.0}, (double[]){0.0, 1.0}, 2);
    CHECK(isfinite(bce) && bce > 30.0);
    CHECK(isfinite(cce) && cce > 30.0);
}

static void test_nan_is_not_hidden(void)
{
    CHECK(isnan(loss_value(LOSS_MSE, (double[]){NAN}, (double[]){1.0}, 1)));
}

static void test_supported_pairs(void)
{
    CHECK(loss_supports(LOSS_MSE, ACT_LINEAR));
    CHECK(loss_supports(LOSS_MSE, ACT_SIGMOID));
    CHECK(!loss_supports(LOSS_MSE, ACT_SOFTMAX));
    CHECK(loss_supports(LOSS_BCE, ACT_SIGMOID));
    CHECK(!loss_supports(LOSS_BCE, ACT_LINEAR));
    CHECK(!loss_supports(LOSS_BCE, ACT_SOFTMAX));
    CHECK(loss_supports(LOSS_CCE, ACT_SOFTMAX));
    CHECK(!loss_supports(LOSS_CCE, ACT_SIGMOID));
    CHECK(!loss_supports((Loss)7, ACT_SIGMOID));
}

static double loss_of_z(Loss loss, Activation act, const double *z, const double *y, size_t n)
{
    double a[3];
    activation_apply(act, z, a, n);
    return loss_value(loss, a, y, n);
}

static void check_delta_numerically(Loss loss, Activation act, const double *y)
{
    double z[3] = {0.4, -1.3, 0.9};
    double a[3], delta[3];
    const double h = 1e-6;
    activation_apply(act, z, a, 3);
    loss_output_delta(loss, act, a, y, delta, 3);
    for (size_t i = 0; i < 3; i++) {
        double saved = z[i];
        z[i] = saved + h;
        double plus = loss_of_z(loss, act, z, y, 3);
        z[i] = saved - h;
        double minus = loss_of_z(loss, act, z, y, 3);
        z[i] = saved;
        CHECK_NEAR(delta[i], (plus - minus) / (2.0 * h), 1e-9);
    }
}

static void test_output_delta_is_dloss_dz(void)
{
    check_delta_numerically(LOSS_MSE, ACT_LINEAR, (double[]){1.0, -2.0, 0.5});
    check_delta_numerically(LOSS_MSE, ACT_SIGMOID, (double[]){1.0, 0.0, 0.5});
    check_delta_numerically(LOSS_MSE, ACT_TANH, (double[]){0.2, -0.4, 0.9});
    check_delta_numerically(LOSS_MSE, ACT_RELU, (double[]){1.0, 0.0, 2.0});
    check_delta_numerically(LOSS_BCE, ACT_SIGMOID, (double[]){1.0, 0.0, 1.0});
    check_delta_numerically(LOSS_CCE, ACT_SOFTMAX, (double[]){0.0, 0.0, 1.0});
}

int main(void)
{
    test_known_values();
    test_perfect_predictions_give_zero();
    test_log_of_zero_is_finite();
    test_nan_is_not_hidden();
    test_supported_pairs();
    test_output_delta_is_dloss_dz();
    return test_summary("loss");
}
