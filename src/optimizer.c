#include "optimizer.h"

#include <math.h>
#include <stdlib.h>

#include "alloc.h"

bool optimizer_config_is_valid(const OptimizerConfig *cfg)
{
    return cfg->learning_rate > 0.0 && isfinite(cfg->learning_rate) &&
           cfg->momentum >= 0.0 && cfg->momentum < 1.0 &&
           cfg->l2 >= 0.0 && isfinite(cfg->l2);
}

NnStatus optimizer_init(Optimizer *opt, const Network *net, const OptimizerConfig *cfg)
{
    *opt = (Optimizer){0};
    if (!optimizer_config_is_valid(cfg)) {
        return NN_ERR_INVALID;
    }
    opt->velocity = nn_calloc(net->num_layers, sizeof *opt->velocity);
    if (opt->velocity == NULL) {
        return NN_ERR_ALLOC;
    }
    opt->num_layers = net->num_layers;
    opt->cfg = *cfg;

    for (size_t l = 0; l < net->num_layers; l++) {
        const Layer *layer = &net->layers[l];
        Velocity *v = &opt->velocity[l];
        NnStatus s = matrix_init(&v->vW, layer->out, layer->in);
        if (s == NN_OK) {
            v->vb = nn_calloc(layer->out, sizeof *v->vb);
            s = v->vb == NULL ? NN_ERR_ALLOC : NN_OK;
        }
        if (s != NN_OK) {
            optimizer_free(opt);
            return s;
        }
    }
    return NN_OK;
}

void optimizer_free(Optimizer *opt)
{
    for (size_t l = 0; l < opt->num_layers; l++) {
        matrix_free(&opt->velocity[l].vW);
        free(opt->velocity[l].vb);
    }
    free(opt->velocity);
    *opt = (Optimizer){0};
}

static void update(double *params, const double *grads, double *velocity, size_t count,
                   double inv_batch, double l2, const OptimizerConfig *cfg)
{
    for (size_t k = 0; k < count; k++) {
        double g = grads[k] * inv_batch + l2 * params[k];
        velocity[k] = cfg->momentum * velocity[k] + g;
        params[k] -= cfg->learning_rate * velocity[k];
    }
}

void optimizer_step(Optimizer *opt, Network *net, size_t batch_size)
{
    double inv_batch = 1.0 / (double)batch_size;
    for (size_t l = 0; l < net->num_layers; l++) {
        Layer *layer = &net->layers[l];
        Velocity *v = &opt->velocity[l];
        update(layer->W.data, layer->dW.data, v->vW.data, layer->out * layer->in, inv_batch,
               opt->cfg.l2, &opt->cfg);
        update(layer->b, layer->db, v->vb, layer->out, inv_batch, 0.0, &opt->cfg);
    }
}
