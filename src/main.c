#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "dataset.h"
#include "model_io.h"
#include "nn.h"
#include "train.h"

#define MAX_HIDDEN 16
#define GRID_STEPS 150
#define CURVE_POINTS 400

typedef struct {
    const char *data_path;
    const char *history_path;
    const char *grid_path;
    const char *save_path;
    const char *model_path;
    const char *out_path;
    size_t hidden[MAX_HIDDEN];
    size_t num_hidden;
    Activation hidden_act;
    Loss loss;
    bool loss_given;
    size_t epochs;
    size_t batch_size;
    double learning_rate;
    double momentum;
    double l2;
    double val_fraction;
    unsigned long long seed;
    size_t print_every;
} Options;

typedef struct {
    size_t print_every;
    size_t epochs;
    bool regression;
    FILE *history;
} Progress;

static int usage(void)
{
    fprintf(stderr,
            "usage: nn train --data FILE --loss mse|bce|cce [options]\n"
            "       nn predict --model FILE --data FILE [--out FILE]\n"
            "train options:\n"
            "  --hidden 16,16     hidden layer sizes, or 'none'   (default 16)\n"
            "  --act tanh         relu|tanh|sigmoid for hidden layers (default tanh)\n"
            "  --epochs 1000      --batch 32      --lr 0.1\n"
            "  --momentum 0       in [0, 1)       --l2 0     weight decay on weights\n"
            "  --val 0.2          validation fraction, 0 to disable\n"
            "  --seed 1           --print-every 100\n"
            "  --history FILE     per-epoch CSV of losses and accuracies\n"
            "  --grid FILE        model predictions over the input space (1 or 2 inputs)\n"
            "  --save FILE        write the trained model\n");
    return 1;
}

static bool parse_size(const char *s, size_t *out)
{
    if (s[0] < '0' || s[0] > '9') {
        return false;
    }
    char *end;
    errno = 0;
    unsigned long long v = strtoull(s, &end, 10);
    if (*end != '\0' || errno == ERANGE || v > SIZE_MAX) {
        return false;
    }
    *out = (size_t)v;
    return true;
}

static bool parse_double(const char *s, double *out)
{
    char *end;
    double v = strtod(s, &end);
    if (end == s || *end != '\0' || !isfinite(v)) {
        return false;
    }
    *out = v;
    return true;
}

static bool parse_hidden(const char *s, Options *o)
{
    o->num_hidden = 0;
    if (strcmp(s, "none") == 0) {
        return true;
    }
    char buf[256];
    if (strlen(s) >= sizeof buf) {
        return false;
    }
    strcpy(buf, s);
    char *tok = buf;
    for (;;) {
        char *comma = strchr(tok, ',');
        if (comma != NULL) {
            *comma = '\0';
        }
        if (o->num_hidden == MAX_HIDDEN || !parse_size(tok, &o->hidden[o->num_hidden]) ||
            o->hidden[o->num_hidden] == 0) {
            return false;
        }
        o->num_hidden++;
        if (comma == NULL) {
            return true;
        }
        tok = comma + 1;
    }
}

static bool parse_activation(const char *s, Activation *out)
{
    if (strcmp(s, "relu") == 0) {
        *out = ACT_RELU;
    } else if (strcmp(s, "tanh") == 0) {
        *out = ACT_TANH;
    } else if (strcmp(s, "sigmoid") == 0) {
        *out = ACT_SIGMOID;
    } else {
        return false;
    }
    return true;
}

static bool parse_options(int argc, char **argv, Options *o)
{
    *o = (Options){.hidden = {16}, .num_hidden = 1, .hidden_act = ACT_TANH, .epochs = 1000,
                   .batch_size = 32, .learning_rate = 0.1, .val_fraction = 0.2, .seed = 1,
                   .print_every = 100};
    for (int i = 2; i < argc; i += 2) {
        if (i + 1 >= argc) {
            return false;
        }
        const char *key = argv[i], *val = argv[i + 1];
        bool ok;
        if (strcmp(key, "--data") == 0) {
            o->data_path = val;
            ok = true;
        } else if (strcmp(key, "--history") == 0) {
            o->history_path = val;
            ok = true;
        } else if (strcmp(key, "--grid") == 0) {
            o->grid_path = val;
            ok = true;
        } else if (strcmp(key, "--save") == 0) {
            o->save_path = val;
            ok = true;
        } else if (strcmp(key, "--model") == 0) {
            o->model_path = val;
            ok = true;
        } else if (strcmp(key, "--out") == 0) {
            o->out_path = val;
            ok = true;
        } else if (strcmp(key, "--hidden") == 0) {
            ok = parse_hidden(val, o);
        } else if (strcmp(key, "--act") == 0) {
            ok = parse_activation(val, &o->hidden_act);
        } else if (strcmp(key, "--loss") == 0) {
            ok = o->loss_given = loss_from_name(val, &o->loss);
        } else if (strcmp(key, "--epochs") == 0) {
            ok = parse_size(val, &o->epochs);
        } else if (strcmp(key, "--batch") == 0) {
            ok = parse_size(val, &o->batch_size);
        } else if (strcmp(key, "--lr") == 0) {
            ok = parse_double(val, &o->learning_rate);
        } else if (strcmp(key, "--momentum") == 0) {
            ok = parse_double(val, &o->momentum) && o->momentum >= 0.0 && o->momentum < 1.0;
        } else if (strcmp(key, "--l2") == 0) {
            ok = parse_double(val, &o->l2) && o->l2 >= 0.0;
        } else if (strcmp(key, "--val") == 0) {
            ok = parse_double(val, &o->val_fraction) && o->val_fraction >= 0.0 &&
                 o->val_fraction < 1.0;
        } else if (strcmp(key, "--seed") == 0) {
            size_t seed;
            ok = parse_size(val, &seed);
            o->seed = seed;
        } else if (strcmp(key, "--print-every") == 0) {
            ok = parse_size(val, &o->print_every);
        } else {
            ok = false;
        }
        if (!ok) {
            fprintf(stderr, "nn: bad value for %s: '%s'\n", key, val);
            return false;
        }
    }
    return true;
}

static Activation output_activation(Loss loss)
{
    switch (loss) {
    case LOSS_BCE:
        return ACT_SIGMOID;
    case LOSS_CCE:
        return ACT_SOFTMAX;
    case LOSS_MSE:
        break;
    }
    return ACT_LINEAR;
}

static void print_stats(const EpochStats *s, bool regression)
{
    printf("Epoch %5zu | Loss: %.4f", s->epoch, s->train_loss);
    if (regression) {
        printf(" | RMSE: %.4f", sqrt(s->train_loss));
    } else if (!isnan(s->train_accuracy)) {
        printf(" | Accuracy: %5.1f%%", 100.0 * s->train_accuracy);
    }
    if (!isnan(s->val_loss)) {
        printf(" | Val loss: %.4f", s->val_loss);
        if (regression) {
            printf(" | Val RMSE: %.4f", sqrt(s->val_loss));
        } else if (!isnan(s->val_accuracy)) {
            printf(" | Val accuracy: %5.1f%%", 100.0 * s->val_accuracy);
        }
    }
    printf("\n");
}

static void on_epoch(const EpochStats *s, void *context)
{
    const Progress *p = context;
    bool last = s->epoch == p->epochs;
    if (p->print_every > 0 && (s->epoch == 1 || s->epoch % p->print_every == 0 || last)) {
        print_stats(s, p->regression);
    }
    if (p->history != NULL) {
        fprintf(p->history, "%zu,%.17g,%.17g,%.17g,%.17g\n", s->epoch, s->train_loss,
                s->train_accuracy, s->val_loss, s->val_accuracy);
    }
}

static void input_range(const Dataset *ds, size_t dim, double *lo, double *hi)
{
    *lo = INFINITY;
    *hi = -INFINITY;
    for (size_t i = 0; i < ds->num_samples; i++) {
        double v = dataset_input(ds, i)[dim];
        *lo = fmin(*lo, v);
        *hi = fmax(*hi, v);
    }
    double pad = 0.1 * (*hi - *lo) + 1e-9;
    *lo -= pad;
    *hi += pad;
}

static void write_prediction(FILE *f, const double *x, size_t nx, const double *a, size_t ny)
{
    for (size_t i = 0; i < nx; i++) {
        fprintf(f, "%.17g,", x[i]);
    }
    for (size_t i = 0; i < ny; i++) {
        fprintf(f, "%.17g%c", a[i], i + 1 < ny ? ',' : '\n');
    }
}

static bool write_grid(const char *path, Network *net, const Dataset *ds)
{
    size_t nx = ds->num_inputs, ny = ds->num_outputs;
    if (nx > 2) {
        fprintf(stderr, "nn: --grid needs 1 or 2 inputs, data has %zu\n", nx);
        return false;
    }
    FILE *f = fopen(path, "w");
    if (f == NULL) {
        perror(path);
        return false;
    }
    for (size_t i = 0; i < nx; i++) {
        fprintf(f, "x%zu,", i);
    }
    for (size_t i = 0; i < ny; i++) {
        fprintf(f, "p%zu%c", i, i + 1 < ny ? ',' : '\n');
    }

    double lo0, hi0, lo1 = 0.0, hi1 = 0.0;
    input_range(ds, 0, &lo0, &hi0);
    if (nx == 1) {
        for (size_t k = 0; k < CURVE_POINTS; k++) {
            double x[1] = {lo0 + (hi0 - lo0) * (double)k / (CURVE_POINTS - 1)};
            write_prediction(f, x, 1, nn_forward(net, x), ny);
        }
    } else {
        input_range(ds, 1, &lo1, &hi1);
        for (size_t r = 0; r < GRID_STEPS; r++) {
            for (size_t c = 0; c < GRID_STEPS; c++) {
                double x[2] = {lo0 + (hi0 - lo0) * (double)c / (GRID_STEPS - 1),
                               lo1 + (hi1 - lo1) * (double)r / (GRID_STEPS - 1)};
                write_prediction(f, x, 2, nn_forward(net, x), ny);
            }
        }
    }
    return fclose(f) == 0;
}

static int fail(const char *what, NnStatus s)
{
    fprintf(stderr, "nn: %s: %s\n", what, nn_status_string(s));
    return 2;
}

static int run_train(const Options *o)
{
    Dataset all, tr, va;
    size_t bad_line;
    NnStatus s = dataset_load_csv(&all, o->data_path, &bad_line);
    if (s == NN_ERR_FORMAT) {
        fprintf(stderr, "nn: %s:%zu: malformed CSV line\n", o->data_path, bad_line);
        return 2;
    }
    if (s != NN_OK) {
        return fail(o->data_path, s);
    }

    bool has_val = o->val_fraction > 0.0;
    if (has_val) {
        s = dataset_split(&all, o->val_fraction, o->seed + 1u, &tr, &va);
        if (s != NN_OK) {
            dataset_free(&all);
            return fail("validation split", s);
        }
    } else {
        tr = all;
        all = (Dataset){0};
    }

    size_t sizes[MAX_HIDDEN + 2];
    Activation acts[MAX_HIDDEN + 1];
    size_t num_layers = o->num_hidden + 1;
    sizes[0] = tr.num_inputs;
    for (size_t l = 0; l < o->num_hidden; l++) {
        sizes[l + 1] = o->hidden[l];
        acts[l] = o->hidden_act;
    }
    sizes[num_layers] = tr.num_outputs;
    acts[num_layers - 1] = output_activation(o->loss);

    Network net;
    s = nn_create(&net, sizes, acts, num_layers, o->seed);
    int rc = 0;
    if (s != NN_OK) {
        rc = fail("network", s);
        goto cleanup_data;
    }

    printf("Data: %zu train, %zu validation samples | Network: %zu", tr.num_samples,
           has_val ? va.num_samples : 0, sizes[0]);
    for (size_t l = 1; l <= num_layers; l++) {
        printf("-%zu", sizes[l]);
    }
    printf("\n");

    Progress progress = {o->print_every, o->epochs, o->loss == LOSS_MSE, NULL};
    if (o->history_path != NULL) {
        progress.history = fopen(o->history_path, "w");
        if (progress.history == NULL) {
            perror(o->history_path);
            rc = 2;
            goto cleanup_net;
        }
        fprintf(progress.history, "epoch,train_loss,train_accuracy,val_loss,val_accuracy\n");
    }

    TrainConfig cfg = {o->epochs, o->batch_size, {o->learning_rate, o->momentum, o->l2},
                       o->loss, o->seed + 2u, on_epoch, &progress};
    clock_t start = clock();
    s = train(&net, &cfg, &tr, has_val ? &va : NULL);
    double seconds = (double)(clock() - start) / CLOCKS_PER_SEC;
    if (progress.history != NULL) {
        fclose(progress.history);
    }
    if (s != NN_OK) {
        rc = fail("training", s);
        goto cleanup_net;
    }
    printf("Trained in %.2f s CPU time\n", seconds);

    if (o->grid_path != NULL && !write_grid(o->grid_path, &net, has_val ? &all : &tr)) {
        rc = 2;
    }
    if (o->save_path != NULL) {
        s = model_save(&net, o->loss, o->save_path);
        if (s != NN_OK) {
            rc = fail(o->save_path, s);
        } else {
            printf("Saved model to %s\n", o->save_path);
        }
    }

cleanup_net:
    nn_free(&net);
cleanup_data:
    dataset_free(&tr);
    if (has_val) {
        dataset_free(&va);
        dataset_free(&all);
    }
    return rc;
}

static bool write_predictions(const char *path, Network *net, const Dataset *ds)
{
    FILE *f = fopen(path, "w");
    if (f == NULL) {
        perror(path);
        return false;
    }
    for (size_t i = 0; i < ds->num_inputs; i++) {
        fprintf(f, "x%zu,", i);
    }
    for (size_t i = 0; i < ds->num_outputs; i++) {
        fprintf(f, "p%zu%c", i, i + 1 < ds->num_outputs ? ',' : '\n');
    }
    for (size_t k = 0; k < ds->num_samples; k++) {
        const double *x = dataset_input(ds, k);
        write_prediction(f, x, ds->num_inputs, nn_forward(net, x), ds->num_outputs);
    }
    return fclose(f) == 0;
}

static int run_predict(const Options *o)
{
    Network net;
    Loss loss;
    NnStatus s = model_load(&net, &loss, o->model_path);
    if (s != NN_OK) {
        return fail(o->model_path, s);
    }
    Dataset ds;
    size_t bad_line;
    s = dataset_load_csv(&ds, o->data_path, &bad_line);
    if (s != NN_OK) {
        nn_free(&net);
        if (s == NN_ERR_FORMAT) {
            fprintf(stderr, "nn: %s:%zu: malformed CSV line\n", o->data_path, bad_line);
            return 2;
        }
        return fail(o->data_path, s);
    }

    int rc = 0;
    if (ds.num_inputs != nn_input_size(&net) || ds.num_outputs != nn_output_size(&net)) {
        fprintf(stderr, "nn: model expects %zu inputs and %zu outputs, data has %zu and %zu\n",
                nn_input_size(&net), nn_output_size(&net), ds.num_inputs, ds.num_outputs);
        rc = 2;
    } else {
        double loss_value_out, accuracy;
        s = evaluate(&net, loss, &ds, &loss_value_out, &accuracy);
        if (s != NN_OK) {
            rc = fail("evaluate", s);
        } else {
            printf("Samples: %zu | Loss (%s): %.4f", ds.num_samples, loss_name(loss),
                   loss_value_out);
            if (loss == LOSS_MSE) {
                printf(" | RMSE: %.4f", sqrt(loss_value_out));
            } else if (!isnan(accuracy)) {
                printf(" | Accuracy: %5.1f%%", 100.0 * accuracy);
            }
            printf("\n");
        }
        if (rc == 0 && o->out_path != NULL && !write_predictions(o->out_path, &net, &ds)) {
            rc = 2;
        }
    }
    dataset_free(&ds);
    nn_free(&net);
    return rc;
}

int main(int argc, char **argv)
{
    if (argc < 2) {
        return usage();
    }
    Options o;
    if (!parse_options(argc, argv, &o)) {
        return usage();
    }
    if (strcmp(argv[1], "train") == 0) {
        if (o.data_path == NULL || !o.loss_given) {
            fprintf(stderr, "nn: train needs --data and --loss\n");
            return usage();
        }
        return run_train(&o);
    }
    if (strcmp(argv[1], "predict") == 0) {
        if (o.data_path == NULL || o.model_path == NULL) {
            fprintf(stderr, "nn: predict needs --model and --data\n");
            return usage();
        }
        return run_predict(&o);
    }
    return usage();
}
