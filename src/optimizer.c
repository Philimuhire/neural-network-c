#include "optimizer.h"

void sgd_step(Network *net, double learning_rate, size_t batch_size)
{
    double scale = learning_rate / (double)batch_size;
    for (size_t l = 0; l < net->num_layers; l++) {
        Layer *layer = &net->layers[l];
        for (size_t k = 0; k < layer->out * layer->in; k++) {
            layer->W.data[k] -= scale * layer->dW.data[k];
        }
        for (size_t i = 0; i < layer->out; i++) {
            layer->b[i] -= scale * layer->db[i];
        }
    }
}
