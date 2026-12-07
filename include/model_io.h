#ifndef NN_MODEL_IO_H
#define NN_MODEL_IO_H

#include "loss.h"
#include "nn.h"
#include "status.h"

#define MODEL_MAX_LAYERS 64
#define MODEL_MAX_UNITS 65536
#define MODEL_MAX_LAYER_WEIGHTS (1u << 24)

NnStatus model_save(const Network *net, Loss loss, const char *path);
NnStatus model_load(Network *net, Loss *loss, const char *path);

#endif
