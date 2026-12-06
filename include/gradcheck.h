#ifndef NN_GRADCHECK_H
#define NN_GRADCHECK_H

#include <stddef.h>

#include "loss.h"
#include "nn.h"
#include "status.h"

typedef struct {
    size_t params_checked;
    double max_error;
    size_t worst_layer;
    double worst_analytic;
    double worst_numeric;
} GradCheckResult;

NnStatus gradcheck(Network *net, Loss loss, const double *inputs, const double *targets,
                   size_t num_samples, double h, GradCheckResult *result);

#endif
