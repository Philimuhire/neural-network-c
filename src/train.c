#include "train.h"

#include <math.h>
#include <stdlib.h>

#include "alloc.h"
#include "optimizer.h"
#include "rng.h"

static size_t argmax(const double *v, size_t n)
{
    size_t best = 0;
    for (size_t i = 1; i < n; i++) {
        if (v[i] > v[best]) {
            best = i;
        }
    }
    return best;
}

static double fraction_correct(Activation act, const double *a, const double *y, size_t n)
{
    if (act == ACT_SOFTMAX) {
        return argmax(a, n) == argmax(y, n) ? 1.0 : 0.0;
    }
    size_t correct = 0;
    for (size_t i = 0; i < n; i++) {
        if ((a[i] >= 0.5) == (y[i] >= 0.5)) {
            correct++;
        }
    }
    return (double)correct / (double)n;
}

static NnStatus check_compatible(const Network *net, Loss loss, const Dataset *ds)
{
    if (ds == NULL || ds->num_samples == 0) {
        return NN_ERR_INVALID;
    }
    if (ds->num_inputs != nn_input_size(net) || ds->num_outputs != nn_output_size(net)) {
        return NN_ERR_INVALID;
    }
    if (!loss_supports(loss, net->layers[net->num_layers - 1].act)) {
        return NN_ERR_INVALID;
    }
    if (!dataset_all_finite(ds)) {
        return NN_ERR_INVALID;
    }
    return NN_OK;
}

NnStatus evaluate(Network *net, Loss loss, const Dataset *ds, double *loss_out,
                  double *accuracy_out)
{
    NnStatus s = check_compatible(net, loss, ds);
    if (s != NN_OK) {
        return s;
    }
    Activation out_act = net->layers[net->num_layers - 1].act;
    bool classifies = out_act == ACT_SIGMOID || out_act == ACT_SOFTMAX;

    double loss_sum = 0.0;
    double correct = 0.0;
    for (size_t i = 0; i < ds->num_samples; i++) {
        const double *a = nn_forward(net, dataset_input(ds, i));
        const double *y = dataset_target(ds, i);
        loss_sum += loss_value(loss, a, y, ds->num_outputs);
        if (classifies) {
            correct += fraction_correct(out_act, a, y, ds->num_outputs);
        }
    }
    *loss_out = loss_sum / (double)ds->num_samples;
    *accuracy_out = classifies ? correct / (double)ds->num_samples : NAN;
    return NN_OK;
}

static NnStatus check_config(const TrainConfig *cfg)
{
    if (cfg->epochs == 0 || cfg->batch_size == 0) {
        return NN_ERR_INVALID;
    }
    return optimizer_config_is_valid(&cfg->optimizer) ? NN_OK : NN_ERR_INVALID;
}

NnStatus train(Network *net, const TrainConfig *cfg, const Dataset *train_set,
               const Dataset *val_set)
{
    NnStatus s = check_config(cfg);
    if (s == NN_OK) {
        s = check_compatible(net, cfg->loss, train_set);
    }
    if (s == NN_OK && val_set != NULL) {
        s = check_compatible(net, cfg->loss, val_set);
    }
    if (s != NN_OK) {
        return s;
    }

    size_t n = train_set->num_samples;
    Optimizer opt;
    s = optimizer_init(&opt, net, &cfg->optimizer);
    if (s != NN_OK) {
        return s;
    }
    size_t *order = nn_calloc(n, sizeof *order);
    if (order == NULL) {
        optimizer_free(&opt);
        return NN_ERR_ALLOC;
    }
    for (size_t i = 0; i < n; i++) {
        order[i] = i;
    }
    Rng rng;
    rng_seed(&rng, cfg->seed);

    for (size_t epoch = 1; epoch <= cfg->epochs; epoch++) {
        rng_shuffle(&rng, order, n);
        for (size_t start = 0; start < n; start += cfg->batch_size) {
            size_t end = start + cfg->batch_size < n ? start + cfg->batch_size : n;
            nn_zero_grad(net);
            for (size_t k = start; k < end; k++) {
                const double *x = dataset_input(train_set, order[k]);
                nn_forward(net, x);
                nn_backward(net, x, dataset_target(train_set, order[k]), cfg->loss);
            }
            optimizer_step(&opt, net, end - start);
        }

        EpochStats stats = {epoch, NAN, NAN, NAN, NAN};
        evaluate(net, cfg->loss, train_set, &stats.train_loss, &stats.train_accuracy);
        if (val_set != NULL) {
            evaluate(net, cfg->loss, val_set, &stats.val_loss, &stats.val_accuracy);
        }
        if (cfg->on_epoch != NULL) {
            cfg->on_epoch(&stats, cfg->context);
        }
        if (!isfinite(stats.train_loss)) {
            s = NN_ERR_DIVERGED;
            break;
        }
    }
    free(order);
    optimizer_free(&opt);
    return s;
}
