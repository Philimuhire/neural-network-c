#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "dataset.h"
#include "model_io.h"
#include "nn.h"
#include "train.h"

static void print_values(const char *label, size_t layer, const double *v, size_t n,
                         double scale)
{
    printf("%s %zu", label, layer);
    for (size_t k = 0; k < n; k++) {
        printf(" %.17g", v[k] * scale);
    }
    printf("\n");
}

static int dump(Network *net, Loss loss, const Dataset *ds)
{
    size_t out = ds->num_outputs;
    double total = 0.0;
    printf("outputs %zu %zu\n", ds->num_samples, out);
    nn_zero_grad(net);
    for (size_t i = 0; i < ds->num_samples; i++) {
        const double *x = dataset_input(ds, i);
        const double *a = nn_forward(net, x);
        total += loss_value(loss, a, dataset_target(ds, i), out);
        for (size_t k = 0; k < out; k++) {
            printf("%.17g%c", a[k], k + 1 < out ? ' ' : '\n');
        }
        if (nn_backward(net, x, dataset_target(ds, i), loss) != NN_OK) {
            return 2;
        }
    }
    printf("loss %.17g\n", total / (double)ds->num_samples);
    double scale = 1.0 / (double)ds->num_samples;
    for (size_t l = 0; l < net->num_layers; l++) {
        const Layer *layer = &net->layers[l];
        print_values("grad_W", l, layer->dW.data, layer->out * layer->in, scale);
        print_values("grad_b", l, layer->db, layer->out, scale);
    }
    return 0;
}

int main(int argc, char **argv)
{
    if (argc != 3 && argc != 8) {
        fprintf(stderr, "usage: dump_grads MODEL DATA\n"
                        "       dump_grads MODEL DATA STEPS LR MOMENTUM L2 OUT_MODEL\n");
        return 1;
    }
    Network net;
    Loss loss;
    Dataset ds;
    size_t bad_line;
    if (model_load(&net, &loss, argv[1]) != NN_OK) {
        fprintf(stderr, "dump_grads: cannot load %s\n", argv[1]);
        return 2;
    }
    if (dataset_load_csv(&ds, argv[2], &bad_line) != NN_OK) {
        fprintf(stderr, "dump_grads: cannot load %s\n", argv[2]);
        nn_free(&net);
        return 2;
    }

    int rc;
    if (argc == 3) {
        rc = dump(&net, loss, &ds);
    } else {
        TrainConfig cfg = {(size_t)strtoull(argv[3], NULL, 10), ds.num_samples,
                           {strtod(argv[4], NULL), strtod(argv[5], NULL), strtod(argv[6], NULL)},
                           loss, 1u, NULL, NULL};
        rc = train(&net, &cfg, &ds, NULL) == NN_OK && model_save(&net, loss, argv[7]) == NN_OK
                 ? 0
                 : 2;
    }
    dataset_free(&ds);
    nn_free(&net);
    return rc;
}
