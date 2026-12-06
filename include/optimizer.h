#ifndef NN_OPTIMIZER_H
#define NN_OPTIMIZER_H

#include <stddef.h>

#include "nn.h"

void sgd_step(Network *net, double learning_rate, size_t batch_size);

#endif
