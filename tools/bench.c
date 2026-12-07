#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include "dataset.h"
#include "nn.h"
#include "optimizer.h"
#include "rng.h"
#include "train.h"

#define REPEATS 5
#define MIN_SECONDS 0.2
#define TRAIN_SAMPLES 1024
#define BATCH 32

typedef struct {
    const char *name;
    size_t sizes[5];
    size_t num_layers;
} BenchNet;

static const BenchNet nets[] = {
    {"2-16-2", {2, 16, 2}, 2},
    {"2-64-64-2", {2, 64, 64, 2}, 3},
    {"64-256-256-10", {64, 256, 256, 10}, 3},
    {"784-128-10", {784, 128, 10}, 2},
    {"784-512-512-10", {784, 512, 512, 10}, 3},
};

static double now(void)
{
    struct timespec ts;
    timespec_get(&ts, TIME_UTC);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static int compare(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static double median(double *v)
{
    qsort(v, REPEATS, sizeof *v, compare);
    return v[REPEATS / 2];
}

static size_t count_params(const Network *net)
{
    size_t p = 0;
    for (size_t l = 0; l < net->num_layers; l++) {
        p += net->layers[l].out * (net->layers[l].in + 1);
    }
    return p;
}

static size_t count_units(const Network *net)
{
    size_t u = 0;
    for (size_t l = 0; l < net->num_layers; l++) {
        u += net->layers[l].out;
    }
    return u;
}

static double time_forward(Network *net, const Dataset *ds)
{
    size_t iters = 1;
    for (;;) {
        double start = now();
        for (size_t k = 0; k < iters; k++) {
            nn_forward(net, dataset_input(ds, k % ds->num_samples));
        }
        double elapsed = now() - start;
        if (elapsed >= MIN_SECONDS) {
            return elapsed / (double)iters;
        }
        iters *= 2;
    }
}

static double time_train_step(Network *net, Optimizer *opt, const Dataset *ds)
{
    double start = now();
    size_t samples = 0;
    while (now() - start < MIN_SECONDS) {
        for (size_t b = 0; b < ds->num_samples; b += BATCH) {
            nn_zero_grad(net);
            for (size_t k = b; k < b + BATCH; k++) {
                const double *x = dataset_input(ds, k);
                nn_forward(net, x);
                nn_backward(net, x, dataset_target(ds, k), LOSS_CCE);
            }
            optimizer_step(opt, net, BATCH);
        }
        samples += ds->num_samples;
    }
    return (now() - start) / (double)samples;
}

static double time_epoch(Network *net, const Dataset *ds)
{
    TrainConfig cfg = {1, BATCH, {0.01, 0.9, 0.0}, LOSS_CCE, 1u, NULL, NULL};
    double start = now();
    train(net, &cfg, ds, NULL);
    return now() - start;
}

static int run(const BenchNet *b)
{
    const Activation acts[] = {ACT_RELU, ACT_RELU, ACT_SOFTMAX};
    Activation layer_acts[3];
    for (size_t l = 0; l < b->num_layers; l++) {
        layer_acts[l] = l + 1 == b->num_layers ? acts[2] : acts[l];
    }
    size_t out = b->sizes[b->num_layers];
    Network net;
    Optimizer opt;
    Dataset ds;
    if (nn_create(&net, b->sizes, layer_acts, b->num_layers, 1u) != NN_OK ||
        optimizer_init(&opt, &net, &(OptimizerConfig){0.01, 0.9, 0.0}) != NN_OK ||
        dataset_init(&ds, TRAIN_SAMPLES, b->sizes[0], out) != NN_OK) {
        fprintf(stderr, "bench: setup failed for %s\n", b->name);
        return 1;
    }
    Rng rng;
    rng_seed(&rng, 2u);
    for (size_t i = 0; i < TRAIN_SAMPLES; i++) {
        for (size_t j = 0; j < b->sizes[0]; j++) {
            dataset_input(&ds, i)[j] = rng_normal(&rng);
        }
        dataset_target(&ds, i)[rng_below(&rng, (uint32_t)out)] = 1.0;
    }

    double fwd[REPEATS], step[REPEATS], epoch[REPEATS];
    time_forward(&net, &ds);
    for (int r = 0; r < REPEATS; r++) {
        fwd[r] = time_forward(&net, &ds);
        step[r] = time_train_step(&net, &opt, &ds);
        epoch[r] = time_epoch(&net, &ds);
    }

    size_t params = count_params(&net);
    size_t bytes = 3 * params * sizeof(double) + 3 * count_units(&net) * sizeof(double);
    double t_fwd = median(fwd);
    printf("| %-15s | %9zu | %8.1f | %12.2f | %8.2f | %13.2f | %10.1f |\n", b->name, params,
           (double)bytes / 1024.0, t_fwd * 1e6, 2.0 * (double)params / t_fwd * 1e-9,
           median(step) * 1e6, median(epoch) * 1e3);

    dataset_free(&ds);
    optimizer_free(&opt);
    nn_free(&net);
    return 0;
}

int main(void)
{
    printf("| %-15s | %9s | %8s | %12s | %8s | %13s | %10s |\n", "network", "params", "KiB",
           "forward (us)", "GFLOP/s", "train/sample", "epoch (ms)");
    printf("|-----------------|-----------|----------|--------------|----------|"
           "---------------|------------|\n");
    int rc = 0;
    for (size_t k = 0; k < sizeof nets / sizeof nets[0]; k++) {
        rc |= run(&nets[k]);
    }
    printf("\nmedian of %d runs | %d samples, batch %d, ReLU hidden, softmax + CCE, momentum"
           " 0.9\ntrain/sample = forward + backward + amortized update, in microseconds\n"
           "epoch = train() for one epoch, including its evaluation pass\n",
           REPEATS, TRAIN_SAMPLES, BATCH);
    return rc;
}
