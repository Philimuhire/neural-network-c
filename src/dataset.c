#include "dataset.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "alloc.h"
#include "rng.h"

static double *alloc_table(size_t rows, size_t cols)
{
    if (rows > SIZE_MAX / cols) {
        return NULL;
    }
    return nn_calloc(rows * cols, sizeof(double));
}

NnStatus dataset_init(Dataset *ds, size_t num_samples, size_t num_inputs, size_t num_outputs)
{
    *ds = (Dataset){0};
    if (num_samples == 0 || num_inputs == 0 || num_outputs == 0) {
        return NN_ERR_INVALID;
    }
    if (num_samples > UINT32_MAX) {
        return NN_ERR_INVALID;
    }
    ds->inputs = alloc_table(num_samples, num_inputs);
    ds->targets = alloc_table(num_samples, num_outputs);
    if (ds->inputs == NULL || ds->targets == NULL) {
        dataset_free(ds);
        return NN_ERR_ALLOC;
    }
    ds->num_samples = num_samples;
    ds->num_inputs = num_inputs;
    ds->num_outputs = num_outputs;
    return NN_OK;
}

void dataset_free(Dataset *ds)
{
    free(ds->inputs);
    free(ds->targets);
    *ds = (Dataset){0};
}

double *dataset_input(const Dataset *ds, size_t i)
{
    return &ds->inputs[i * ds->num_inputs];
}

double *dataset_target(const Dataset *ds, size_t i)
{
    return &ds->targets[i * ds->num_outputs];
}

bool dataset_all_finite(const Dataset *ds)
{
    for (size_t k = 0; k < ds->num_samples * ds->num_inputs; k++) {
        if (!isfinite(ds->inputs[k])) {
            return false;
        }
    }
    for (size_t k = 0; k < ds->num_samples * ds->num_outputs; k++) {
        if (!isfinite(ds->targets[k])) {
            return false;
        }
    }
    return true;
}

static void copy_sample(Dataset *dst, size_t to, const Dataset *src, size_t from)
{
    memcpy(dataset_input(dst, to), dataset_input(src, from), src->num_inputs * sizeof(double));
    memcpy(dataset_target(dst, to), dataset_target(src, from), src->num_outputs * sizeof(double));
}

NnStatus dataset_split(const Dataset *src, double val_fraction, uint64_t seed,
                       Dataset *train, Dataset *val)
{
    *train = (Dataset){0};
    *val = (Dataset){0};
    if (!(val_fraction > 0.0 && val_fraction < 1.0)) {
        return NN_ERR_INVALID;
    }
    size_t n = src->num_samples;
    size_t n_val = (size_t)(val_fraction * (double)n + 0.5);
    if (n_val == 0 || n_val >= n) {
        return NN_ERR_INVALID;
    }

    size_t *order = nn_calloc(n, sizeof *order);
    if (order == NULL) {
        return NN_ERR_ALLOC;
    }
    NnStatus s = dataset_init(val, n_val, src->num_inputs, src->num_outputs);
    if (s == NN_OK) {
        s = dataset_init(train, n - n_val, src->num_inputs, src->num_outputs);
    }
    if (s != NN_OK) {
        dataset_free(val);
        free(order);
        return s;
    }

    for (size_t i = 0; i < n; i++) {
        order[i] = i;
    }
    Rng rng;
    rng_seed(&rng, seed);
    rng_shuffle(&rng, order, n);
    for (size_t i = 0; i < n_val; i++) {
        copy_sample(val, i, src, order[i]);
    }
    for (size_t i = n_val; i < n; i++) {
        copy_sample(train, i - n_val, src, order[i]);
    }
    free(order);
    return NN_OK;
}
