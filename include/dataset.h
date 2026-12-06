#ifndef NN_DATASET_H
#define NN_DATASET_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "status.h"

typedef struct {
    size_t num_samples;
    size_t num_inputs;
    size_t num_outputs;
    double *inputs;
    double *targets;
} Dataset;

NnStatus dataset_init(Dataset *ds, size_t num_samples, size_t num_inputs, size_t num_outputs);
void dataset_free(Dataset *ds);

double *dataset_input(const Dataset *ds, size_t i);
double *dataset_target(const Dataset *ds, size_t i);
bool dataset_all_finite(const Dataset *ds);

/* Header must be x0,...,xK,y0,...,yM. On NN_ERR_FORMAT, bad_line is the 1-based line number. */
NnStatus dataset_load_csv(Dataset *ds, const char *path, size_t *bad_line);

NnStatus dataset_split(const Dataset *src, double val_fraction, uint64_t seed,
                       Dataset *train, Dataset *val);

#endif
