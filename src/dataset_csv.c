#include "dataset.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "alloc.h"

#define CSV_MAX_LINE 4096

typedef struct {
    double *values;
    size_t count;
    size_t capacity;
} Buffer;

static NnStatus buffer_push(Buffer *b, double v)
{
    if (b->count == b->capacity) {
        size_t capacity = b->capacity == 0 ? 1024 : b->capacity * 2;
        if (capacity > SIZE_MAX / sizeof(double)) {
            return NN_ERR_ALLOC;
        }
        double *grown = nn_realloc(b->values, capacity * sizeof(double));
        if (grown == NULL) {
            return NN_ERR_ALLOC;
        }
        b->values = grown;
        b->capacity = capacity;
    }
    b->values[b->count++] = v;
    return NN_OK;
}

static bool read_line(FILE *f, char *line, bool *too_long)
{
    if (fgets(line, CSV_MAX_LINE, f) == NULL) {
        return false;
    }
    size_t len = strlen(line);
    *too_long = len == CSV_MAX_LINE - 1 && line[len - 1] != '\n' && !feof(f);
    while (len > 0 && (line[len - 1] == '\n' || line[len - 1] == '\r')) {
        line[--len] = '\0';
    }
    return true;
}

static bool token_is(const char *token, size_t len, char prefix, size_t index)
{
    char expected[32];
    int n = snprintf(expected, sizeof expected, "%c%zu", prefix, index);
    return n > 0 && (size_t)n == len && strncmp(token, expected, len) == 0;
}

static bool parse_header(const char *line, size_t *num_inputs, size_t *num_outputs)
{
    size_t nx = 0, ny = 0;
    const char *p = line;
    for (;;) {
        const char *comma = strchr(p, ',');
        size_t len = comma != NULL ? (size_t)(comma - p) : strlen(p);
        if (ny == 0 && token_is(p, len, 'x', nx)) {
            nx++;
        } else if (nx > 0 && token_is(p, len, 'y', ny)) {
            ny++;
        } else {
            return false;
        }
        if (comma == NULL) {
            break;
        }
        p = comma + 1;
    }
    *num_inputs = nx;
    *num_outputs = ny;
    return ny > 0;
}

static NnStatus parse_row(const char *line, size_t columns, Buffer *b)
{
    const char *p = line;
    for (size_t c = 0; c < columns; c++) {
        char *end;
        double v = strtod(p, &end);
        if (end == p || !isfinite(v)) {
            return NN_ERR_FORMAT;
        }
        char expected = c + 1 < columns ? ',' : '\0';
        if (*end != expected) {
            return NN_ERR_FORMAT;
        }
        NnStatus s = buffer_push(b, v);
        if (s != NN_OK) {
            return s;
        }
        p = end + 1;
    }
    return NN_OK;
}

static NnStatus read_rows(FILE *f, size_t columns, Buffer *b, size_t *rows, size_t *line_no)
{
    char line[CSV_MAX_LINE];
    bool too_long;
    while (read_line(f, line, &too_long)) {
        (*line_no)++;
        if (too_long) {
            return NN_ERR_FORMAT;
        }
        if (line[0] == '\0') {
            continue;
        }
        NnStatus s = parse_row(line, columns, b);
        if (s != NN_OK) {
            return s;
        }
        (*rows)++;
    }
    if (ferror(f)) {
        return NN_ERR_IO;
    }
    if (*rows == 0) {
        (*line_no)++;
        return NN_ERR_FORMAT;
    }
    return NN_OK;
}

NnStatus dataset_load_csv(Dataset *ds, const char *path, size_t *bad_line)
{
    *ds = (Dataset){0};
    *bad_line = 0;
    FILE *f = fopen(path, "r");
    if (f == NULL) {
        return NN_ERR_IO;
    }

    char line[CSV_MAX_LINE];
    bool too_long = false;
    size_t nx = 0, ny = 0;
    if (!read_line(f, line, &too_long) || too_long || !parse_header(line, &nx, &ny)) {
        fclose(f);
        *bad_line = 1;
        return NN_ERR_FORMAT;
    }

    Buffer b = {0};
    size_t rows = 0, line_no = 1;
    NnStatus s = read_rows(f, nx + ny, &b, &rows, &line_no);
    fclose(f);
    if (s == NN_OK) {
        s = dataset_init(ds, rows, nx, ny);
    }
    if (s == NN_OK) {
        for (size_t i = 0; i < rows; i++) {
            const double *row = &b.values[i * (nx + ny)];
            memcpy(dataset_input(ds, i), row, nx * sizeof(double));
            memcpy(dataset_target(ds, i), row + nx, ny * sizeof(double));
        }
    } else if (s == NN_ERR_FORMAT) {
        *bad_line = line_no;
    }
    free(b.values);
    return s;
}
