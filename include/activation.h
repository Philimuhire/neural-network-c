#ifndef NN_ACTIVATION_H
#define NN_ACTIVATION_H

#include <stdbool.h>
#include <stddef.h>

typedef enum {
    ACT_LINEAR,
    ACT_SIGMOID,
    ACT_TANH,
    ACT_RELU,
    ACT_SOFTMAX
} Activation;

bool activation_is_valid(Activation act);
void activation_apply(Activation act, const double *z, double *a, size_t n);
double activation_derivative_from_output(Activation act, double a);
const char *activation_name(Activation act);
bool activation_from_name(const char *name, Activation *out);

#endif
