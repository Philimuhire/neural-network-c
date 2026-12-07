#ifndef NN_TRAIN_H
#define NN_TRAIN_H

#include <stddef.h>
#include <stdint.h>

#include "dataset.h"
#include "loss.h"
#include "nn.h"
#include "optimizer.h"
#include "status.h"

typedef struct {
    size_t epoch;
    double train_loss;
    double train_accuracy;
    double val_loss;
    double val_accuracy;
} EpochStats;

typedef void (*EpochCallback)(const EpochStats *stats, void *context);

typedef struct {
    size_t epochs;
    size_t batch_size;
    OptimizerConfig optimizer;
    Loss loss;
    uint64_t seed;
    EpochCallback on_epoch;
    void *context;
} TrainConfig;

/* accuracy is NAN when the output activation is not sigmoid or softmax. */
NnStatus evaluate(Network *net, Loss loss, const Dataset *ds, double *loss_out,
                  double *accuracy_out);

/* val_set may be NULL; its stats are then NAN. */
NnStatus train(Network *net, const TrainConfig *cfg, const Dataset *train_set,
               const Dataset *val_set);

#endif
