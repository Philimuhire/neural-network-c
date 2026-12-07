#include "activation.h"

#include <assert.h>
#include <math.h>
#include <string.h>

bool activation_is_valid(Activation act)
{
    switch (act) {
    case ACT_LINEAR:
    case ACT_SIGMOID:
    case ACT_TANH:
    case ACT_RELU:
    case ACT_SOFTMAX:
        return true;
    }
    return false;
}

static double sigmoid(double z)
{
    if (z >= 0.0) {
        return 1.0 / (1.0 + exp(-z));
    }
    double e = exp(z);
    return e / (1.0 + e);
}

static void softmax(const double *z, double *a, size_t n)
{
    double max = z[0];
    for (size_t i = 1; i < n; i++) {
        if (z[i] > max) {
            max = z[i];
        }
    }
    double sum = 0.0;
    for (size_t i = 0; i < n; i++) {
        a[i] = exp(z[i] - max);
        sum += a[i];
    }
    for (size_t i = 0; i < n; i++) {
        a[i] /= sum;
    }
}

void activation_apply(Activation act, const double *z, double *a, size_t n)
{
    switch (act) {
    case ACT_LINEAR:
        for (size_t i = 0; i < n; i++) {
            a[i] = z[i];
        }
        break;
    case ACT_SIGMOID:
        for (size_t i = 0; i < n; i++) {
            a[i] = sigmoid(z[i]);
        }
        break;
    case ACT_TANH:
        for (size_t i = 0; i < n; i++) {
            a[i] = tanh(z[i]);
        }
        break;
    case ACT_RELU:
        for (size_t i = 0; i < n; i++) {
            a[i] = z[i] > 0.0 ? z[i] : 0.0;
        }
        break;
    case ACT_SOFTMAX:
        softmax(z, a, n);
        break;
    }
}

double activation_derivative_from_output(Activation act, double a)
{
    switch (act) {
    case ACT_LINEAR:
        return 1.0;
    case ACT_SIGMOID:
        return a * (1.0 - a);
    case ACT_TANH:
        return 1.0 - a * a;
    case ACT_RELU:
        return a > 0.0 ? 1.0 : 0.0;
    case ACT_SOFTMAX:
        break;
    }
    assert(0 && "softmax has no element-wise derivative");
    return 0.0;
}

static const char *const activation_names[] = {"linear", "sigmoid", "tanh", "relu", "softmax"};

const char *activation_name(Activation act)
{
    return activation_is_valid(act) ? activation_names[act] : "?";
}

bool activation_from_name(const char *name, Activation *out)
{
    for (size_t k = 0; k < sizeof activation_names / sizeof activation_names[0]; k++) {
        if (strcmp(name, activation_names[k]) == 0) {
            *out = (Activation)k;
            return true;
        }
    }
    return false;
}
