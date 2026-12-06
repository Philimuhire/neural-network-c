#include "nn.h"

#include <math.h>
#include <stdlib.h>

#include "alloc.h"
#include "rng.h"

static NnStatus validate_config(const size_t *sizes, const Activation *acts, size_t num_layers)
{
    if (sizes == NULL || acts == NULL || num_layers == 0) {
        return NN_ERR_INVALID;
    }
    for (size_t i = 0; i <= num_layers; i++) {
        if (sizes[i] == 0) {
            return NN_ERR_INVALID;
        }
    }
    for (size_t l = 0; l < num_layers; l++) {
        if (!activation_is_valid(acts[l])) {
            return NN_ERR_INVALID;
        }
        bool is_output = l == num_layers - 1;
        if (acts[l] == ACT_SOFTMAX && (!is_output || sizes[l + 1] < 2)) {
            return NN_ERR_INVALID;
        }
    }
    return NN_OK;
}

static double init_std(const Layer *layer)
{
    if (layer->act == ACT_RELU) {
        return sqrt(2.0 / (double)layer->in);
    }
    return sqrt(2.0 / (double)(layer->in + layer->out));
}

static NnStatus layer_init(Layer *layer, size_t in, size_t out, Activation act, Rng *rng)
{
    layer->in = in;
    layer->out = out;
    layer->act = act;

    NnStatus s = matrix_init(&layer->W, out, in);
    if (s != NN_OK) {
        return s;
    }
    s = matrix_init(&layer->dW, out, in);
    if (s != NN_OK) {
        return s;
    }
    layer->b = nn_calloc(out, sizeof *layer->b);
    layer->z = nn_calloc(out, sizeof *layer->z);
    layer->a = nn_calloc(out, sizeof *layer->a);
    layer->delta = nn_calloc(out, sizeof *layer->delta);
    layer->db = nn_calloc(out, sizeof *layer->db);
    if (layer->b == NULL || layer->z == NULL || layer->a == NULL ||
        layer->delta == NULL || layer->db == NULL) {
        return NN_ERR_ALLOC;
    }

    double std = init_std(layer);
    for (size_t k = 0; k < out * in; k++) {
        layer->W.data[k] = std * rng_normal(rng);
    }
    return NN_OK;
}

NnStatus nn_create(Network *net, const size_t *sizes, const Activation *acts,
                   size_t num_layers, uint64_t seed)
{
    net->num_layers = 0;
    net->layers = NULL;

    NnStatus s = validate_config(sizes, acts, num_layers);
    if (s != NN_OK) {
        return s;
    }

    net->layers = nn_calloc(num_layers, sizeof *net->layers);
    if (net->layers == NULL) {
        return NN_ERR_ALLOC;
    }
    net->num_layers = num_layers;

    Rng rng;
    rng_seed(&rng, seed);
    for (size_t l = 0; l < num_layers; l++) {
        s = layer_init(&net->layers[l], sizes[l], sizes[l + 1], acts[l], &rng);
        if (s != NN_OK) {
            nn_free(net);
            return s;
        }
    }
    return NN_OK;
}

void nn_free(Network *net)
{
    for (size_t l = 0; l < net->num_layers; l++) {
        Layer *layer = &net->layers[l];
        matrix_free(&layer->W);
        free(layer->b);
        free(layer->z);
        free(layer->a);
        free(layer->delta);
        matrix_free(&layer->dW);
        free(layer->db);
    }
    free(net->layers);
    net->layers = NULL;
    net->num_layers = 0;
}

size_t nn_input_size(const Network *net)
{
    return net->layers[0].in;
}

size_t nn_output_size(const Network *net)
{
    return net->layers[net->num_layers - 1].out;
}

const double *nn_forward(Network *net, const double *input)
{
    const double *x = input;
    for (size_t l = 0; l < net->num_layers; l++) {
        Layer *layer = &net->layers[l];
        matrix_matvec(&layer->W, x, layer->z);
        for (size_t i = 0; i < layer->out; i++) {
            layer->z[i] += layer->b[i];
        }
        activation_apply(layer->act, layer->z, layer->a, layer->out);
        x = layer->a;
    }
    return x;
}

void nn_zero_grad(Network *net)
{
    for (size_t l = 0; l < net->num_layers; l++) {
        Layer *layer = &net->layers[l];
        for (size_t k = 0; k < layer->dW.rows * layer->dW.cols; k++) {
            layer->dW.data[k] = 0.0;
        }
        for (size_t i = 0; i < layer->out; i++) {
            layer->db[i] = 0.0;
        }
    }
}

NnStatus nn_backward(Network *net, const double *input, const double *target, Loss loss)
{
    Layer *last = &net->layers[net->num_layers - 1];
    if (!loss_supports(loss, last->act)) {
        return NN_ERR_INVALID;
    }
    loss_output_delta(loss, last->act, last->a, target, last->delta, last->out);

    for (size_t l = net->num_layers; l-- > 0;) {
        Layer *layer = &net->layers[l];
        const double *prev_a = l == 0 ? input : net->layers[l - 1].a;

        matrix_add_outer(&layer->dW, layer->delta, prev_a);
        for (size_t i = 0; i < layer->out; i++) {
            layer->db[i] += layer->delta[i];
        }

        if (l > 0) {
            Layer *prev = &net->layers[l - 1];
            matrix_matvec_transposed(&layer->W, layer->delta, prev->delta);
            for (size_t j = 0; j < prev->out; j++) {
                prev->delta[j] *= activation_derivative_from_output(prev->act, prev->a[j]);
            }
        }
    }
    return NN_OK;
}
