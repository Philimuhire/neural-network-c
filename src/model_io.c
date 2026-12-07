#include "model_io.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MODEL_MAGIC "NNC"
#define MODEL_VERSION "1"
#define TOKEN_MAX 64

static bool write_values(FILE *f, const double *v, size_t count, size_t per_line)
{
    for (size_t k = 0; k < count; k++) {
        char sep = (k + 1) % per_line == 0 || k + 1 == count ? '\n' : ' ';
        if (fprintf(f, "%.17g%c", v[k], sep) < 0) {
            return false;
        }
    }
    return true;
}

NnStatus model_save(const Network *net, Loss loss, const char *path)
{
    FILE *f = fopen(path, "w");
    if (f == NULL) {
        return NN_ERR_IO;
    }
    bool ok = fprintf(f, "%s %s\nloss %s\nlayers %zu\ninput %zu\n", MODEL_MAGIC, MODEL_VERSION,
                      loss_name(loss), net->num_layers, net->layers[0].in) > 0;
    for (size_t l = 0; ok && l < net->num_layers; l++) {
        ok = fprintf(f, "layer %zu %s\n", net->layers[l].out,
                     activation_name(net->layers[l].act)) > 0;
    }
    for (size_t l = 0; ok && l < net->num_layers; l++) {
        const Layer *layer = &net->layers[l];
        ok = fprintf(f, "weights %zu\n", l) > 0 &&
             write_values(f, layer->W.data, layer->out * layer->in, layer->in) &&
             fprintf(f, "biases %zu\n", l) > 0 &&
             write_values(f, layer->b, layer->out, layer->out);
    }
    ok = ok && fprintf(f, "end\n") > 0;
    if (fclose(f) != 0) {
        ok = false;
    }
    return ok ? NN_OK : NN_ERR_IO;
}

static bool next_token(FILE *f, char *buf)
{
    int c;
    do {
        c = fgetc(f);
    } while (c == ' ' || c == '\n' || c == '\t' || c == '\r');
    size_t len = 0;
    while (c != EOF && c != ' ' && c != '\n' && c != '\t' && c != '\r') {
        if (len + 1 == TOKEN_MAX) {
            return false;
        }
        buf[len++] = (char)c;
        c = fgetc(f);
    }
    buf[len] = '\0';
    return len > 0;
}

static bool expect(FILE *f, const char *word)
{
    char tok[TOKEN_MAX];
    return next_token(f, tok) && strcmp(tok, word) == 0;
}

static bool read_size(FILE *f, size_t max, size_t *out)
{
    char tok[TOKEN_MAX];
    if (!next_token(f, tok) || tok[0] < '0' || tok[0] > '9') {
        return false;
    }
    char *end;
    unsigned long long v = strtoull(tok, &end, 10);
    if (*end != '\0' || v == 0 || v > max) {
        return false;
    }
    *out = (size_t)v;
    return true;
}

static bool read_values(FILE *f, double *v, size_t count)
{
    char tok[TOKEN_MAX];
    for (size_t k = 0; k < count; k++) {
        if (!next_token(f, tok)) {
            return false;
        }
        char *end;
        v[k] = strtod(tok, &end);
        if (end == tok || *end != '\0' || !isfinite(v[k])) {
            return false;
        }
    }
    return true;
}

static bool read_section(FILE *f, const char *name, size_t index)
{
    char tok[TOKEN_MAX];
    char want[32];
    snprintf(want, sizeof want, "%zu", index);
    return expect(f, name) && next_token(f, tok) && strcmp(tok, want) == 0;
}

static bool read_architecture(FILE *f, Loss *loss, size_t *num_layers, size_t *sizes,
                              Activation *acts)
{
    char tok[TOKEN_MAX];
    if (!expect(f, MODEL_MAGIC) || !next_token(f, tok) || strcmp(tok, MODEL_VERSION) != 0) {
        return false;
    }
    if (!expect(f, "loss") || !next_token(f, tok) || !loss_from_name(tok, loss)) {
        return false;
    }
    if (!expect(f, "layers") || !read_size(f, MODEL_MAX_LAYERS, num_layers)) {
        return false;
    }
    if (!expect(f, "input") || !read_size(f, MODEL_MAX_UNITS, &sizes[0])) {
        return false;
    }
    for (size_t l = 0; l < *num_layers; l++) {
        if (!expect(f, "layer") || !read_size(f, MODEL_MAX_UNITS, &sizes[l + 1]) ||
            !next_token(f, tok) || !activation_from_name(tok, &acts[l])) {
            return false;
        }
        if (sizes[l] * sizes[l + 1] > MODEL_MAX_LAYER_WEIGHTS) {
            return false;
        }
    }
    return true;
}

static bool read_parameters(FILE *f, Network *net)
{
    for (size_t l = 0; l < net->num_layers; l++) {
        Layer *layer = &net->layers[l];
        if (!read_section(f, "weights", l) ||
            !read_values(f, layer->W.data, layer->out * layer->in) ||
            !read_section(f, "biases", l) || !read_values(f, layer->b, layer->out)) {
            return false;
        }
    }
    char tok[TOKEN_MAX];
    return expect(f, "end") && !next_token(f, tok) && feof(f);
}

NnStatus model_load(Network *net, Loss *loss, const char *path)
{
    *net = (Network){0};
    FILE *f = fopen(path, "r");
    if (f == NULL) {
        return NN_ERR_IO;
    }

    size_t num_layers = 0;
    size_t sizes[MODEL_MAX_LAYERS + 1];
    Activation acts[MODEL_MAX_LAYERS];
    Loss file_loss;
    if (!read_architecture(f, &file_loss, &num_layers, sizes, acts)) {
        fclose(f);
        return NN_ERR_FORMAT;
    }

    NnStatus s = nn_create(net, sizes, acts, num_layers, 0u);
    if (s == NN_ERR_INVALID) {
        s = NN_ERR_FORMAT;
    }
    if (s == NN_OK && !loss_supports(file_loss, acts[num_layers - 1])) {
        s = NN_ERR_FORMAT;
    }
    if (s == NN_OK && !read_parameters(f, net)) {
        s = NN_ERR_FORMAT;
    }
    if (ferror(f)) {
        s = NN_ERR_IO;
    }
    fclose(f);
    if (s != NN_OK) {
        nn_free(net);
        return s;
    }
    *loss = file_loss;
    return NN_OK;
}
