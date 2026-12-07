#ifndef NN_LOSS_H
#define NN_LOSS_H

#include <stdbool.h>
#include <stddef.h>

#include "activation.h"

typedef enum {
    LOSS_MSE,
    LOSS_BCE,
    LOSS_CCE
} Loss;

bool loss_supports(Loss loss, Activation output_act);
const char *loss_name(Loss loss);
bool loss_from_name(const char *name, Loss *out);
double loss_value(Loss loss, const double *a, const double *y, size_t n);
void loss_output_delta(Loss loss, Activation output_act, const double *a, const double *y,
                       double *delta, size_t n);

#endif
