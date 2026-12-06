#ifndef NN_NN_H
#define NN_NN_H

#include <stddef.h>
#include <stdint.h>

#include "activation.h"
#include "loss.h"
#include "matrix.h"
#include "status.h"

typedef struct {
    size_t in;
    size_t out;
    Activation act;
    Matrix W;
    double *b;
    double *z;
    double *a;
    double *delta;
    Matrix dW;
    double *db;
} Layer;

typedef struct {
    size_t num_layers;
    Layer *layers;
} Network;

/* sizes has num_layers + 1 entries (input size first), acts has num_layers. */
NnStatus nn_create(Network *net, const size_t *sizes, const Activation *acts,
                   size_t num_layers, uint64_t seed);
void nn_free(Network *net);

size_t nn_input_size(const Network *net);
size_t nn_output_size(const Network *net);

const double *nn_forward(Network *net, const double *input);

void nn_zero_grad(Network *net);
/* Must follow nn_forward(net, input). Adds this sample's gradient to dW and db. */
NnStatus nn_backward(Network *net, const double *input, const double *target, Loss loss);

#endif
