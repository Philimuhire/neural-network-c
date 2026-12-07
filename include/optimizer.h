#ifndef NN_OPTIMIZER_H
#define NN_OPTIMIZER_H

#include <stdbool.h>
#include <stddef.h>

#include "matrix.h"
#include "nn.h"
#include "status.h"

typedef struct {
    double learning_rate;
    double momentum;
    double l2;
} OptimizerConfig;

typedef struct {
    Matrix vW;
    double *vb;
} Velocity;

typedef struct {
    OptimizerConfig cfg;
    size_t num_layers;
    Velocity *velocity;
} Optimizer;

bool optimizer_config_is_valid(const OptimizerConfig *cfg);
NnStatus optimizer_init(Optimizer *opt, const Network *net, const OptimizerConfig *cfg);
void optimizer_free(Optimizer *opt);
void optimizer_step(Optimizer *opt, Network *net, size_t batch_size);

#endif
