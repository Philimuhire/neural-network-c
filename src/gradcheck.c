#include "gradcheck.h"

#include <math.h>

static double batch_loss(Network *net, Loss loss, const double *inputs, const double *targets,
                         size_t num_samples)
{
    size_t in = nn_input_size(net);
    size_t out = nn_output_size(net);
    double sum = 0.0;
    for (size_t s = 0; s < num_samples; s++) {
        const double *a = nn_forward(net, &inputs[s * in]);
        sum += loss_value(loss, a, &targets[s * out], out);
    }
    return sum / (double)num_samples;
}

typedef struct {
    Network *net;
    Loss loss;
    const double *inputs;
    const double *targets;
    size_t num_samples;
    double h;
} Problem;

static void check_params(const Problem *p, size_t layer, double *params, const double *grads,
                         size_t count, GradCheckResult *result)
{
    for (size_t k = 0; k < count; k++) {
        double saved = params[k];
        params[k] = saved + p->h;
        double loss_plus = batch_loss(p->net, p->loss, p->inputs, p->targets, p->num_samples);
        params[k] = saved - p->h;
        double loss_minus = batch_loss(p->net, p->loss, p->inputs, p->targets, p->num_samples);
        params[k] = saved;

        double numeric = (loss_plus - loss_minus) / (2.0 * p->h);
        double analytic = grads[k] / (double)p->num_samples;
        double scale = fmax(1.0, fmax(fabs(analytic), fabs(numeric)));
        double error = fabs(analytic - numeric) / scale;

        result->params_checked++;
        if (!(error <= result->max_error)) {
            result->max_error = error;
            result->worst_layer = layer;
            result->worst_analytic = analytic;
            result->worst_numeric = numeric;
        }
    }
}

NnStatus gradcheck(Network *net, Loss loss, const double *inputs, const double *targets,
                   size_t num_samples, double h, GradCheckResult *result)
{
    *result = (GradCheckResult){0};
    if (num_samples == 0 || !(h > 0.0)) {
        return NN_ERR_INVALID;
    }

    size_t in = nn_input_size(net);
    size_t out = nn_output_size(net);
    nn_zero_grad(net);
    for (size_t s = 0; s < num_samples; s++) {
        nn_forward(net, &inputs[s * in]);
        NnStatus st = nn_backward(net, &inputs[s * in], &targets[s * out], loss);
        if (st != NN_OK) {
            return st;
        }
    }

    Problem p = {net, loss, inputs, targets, num_samples, h};
    for (size_t l = 0; l < net->num_layers; l++) {
        Layer *layer = &net->layers[l];
        check_params(&p, l, layer->W.data, layer->dW.data, layer->out * layer->in, result);
        check_params(&p, l, layer->b, layer->db, layer->out, result);
    }
    return NN_OK;
}
