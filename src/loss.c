#include "loss.h"

#include <math.h>
#include <string.h>

#define LOG_FLOOR 1e-15

static double safe_log(double x)
{
    return log(x > LOG_FLOOR ? x : LOG_FLOOR);
}

bool loss_supports(Loss loss, Activation output_act)
{
    switch (loss) {
    case LOSS_MSE:
        return activation_is_valid(output_act) && output_act != ACT_SOFTMAX;
    case LOSS_BCE:
        return output_act == ACT_SIGMOID;
    case LOSS_CCE:
        return output_act == ACT_SOFTMAX;
    }
    return false;
}

double loss_value(Loss loss, const double *a, const double *y, size_t n)
{
    double sum = 0.0;
    switch (loss) {
    case LOSS_MSE:
        for (size_t i = 0; i < n; i++) {
            double d = a[i] - y[i];
            sum += d * d;
        }
        return sum / (double)n;
    case LOSS_BCE:
        for (size_t i = 0; i < n; i++) {
            sum -= y[i] * safe_log(a[i]) + (1.0 - y[i]) * safe_log(1.0 - a[i]);
        }
        return sum / (double)n;
    case LOSS_CCE:
        for (size_t i = 0; i < n; i++) {
            sum -= y[i] * safe_log(a[i]);
        }
        return sum;
    }
    return NAN;
}

void loss_output_delta(Loss loss, Activation output_act, const double *a, const double *y,
                       double *delta, size_t n)
{
    switch (loss) {
    case LOSS_MSE:
        for (size_t i = 0; i < n; i++) {
            delta[i] = 2.0 * (a[i] - y[i]) / (double)n
                       * activation_derivative_from_output(output_act, a[i]);
        }
        break;
    case LOSS_BCE:
        for (size_t i = 0; i < n; i++) {
            delta[i] = (a[i] - y[i]) / (double)n;
        }
        break;
    case LOSS_CCE:
        for (size_t i = 0; i < n; i++) {
            delta[i] = a[i] - y[i];
        }
        break;
    }
}

static const char *const loss_names[] = {"mse", "bce", "cce"};

const char *loss_name(Loss loss)
{
    return loss <= LOSS_CCE ? loss_names[loss] : "?";
}

bool loss_from_name(const char *name, Loss *out)
{
    for (size_t k = 0; k < sizeof loss_names / sizeof loss_names[0]; k++) {
        if (strcmp(name, loss_names[k]) == 0) {
            *out = (Loss)k;
            return true;
        }
    }
    return false;
}
