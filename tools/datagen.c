#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "rng.h"

#define PI 3.141592653589793

typedef struct {
    Rng rng;
    double noise;
} Gen;

static double uniform(Gen *g, double lo, double hi)
{
    return lo + (hi - lo) * rng_uniform(&g->rng);
}

static double jitter(Gen *g)
{
    return g->noise * rng_normal(&g->rng);
}

static void row_binary(Gen *g, FILE *f, double x0, double x1, int label)
{
    double n0 = jitter(g);
    double n1 = jitter(g);
    fprintf(f, "%.17g,%.17g,%d\n", x0 + n0, x1 + n1, label);
}

static void gen_xor(Gen *g, FILE *f, size_t n)
{
    fprintf(f, "x0,x1,y0\n");
    for (size_t i = 0; i < n; i++) {
        double x0 = uniform(g, -1.0, 1.0);
        double x1 = uniform(g, -1.0, 1.0);
        int label = (x0 > 0.0) != (x1 > 0.0);
        row_binary(g, f, x0, x1, label);
    }
}

static void gen_linear(Gen *g, FILE *f, size_t n)
{
    fprintf(f, "x0,x1,y0\n");
    for (size_t i = 0; i < n; i++) {
        double x0 = uniform(g, -1.0, 1.0);
        double x1 = uniform(g, -1.0, 1.0);
        int label = x1 > 0.5 * x0 + 0.1;
        row_binary(g, f, x0, x1, label);
    }
}

static void gen_moons(Gen *g, FILE *f, size_t n)
{
    fprintf(f, "x0,x1,y0\n");
    for (size_t i = 0; i < n; i++) {
        double t = uniform(g, 0.0, PI);
        int label = (int)(i % 2);
        double x0 = label ? 1.0 - cos(t) : cos(t);
        double x1 = label ? 0.5 - sin(t) : sin(t);
        row_binary(g, f, x0, x1, label);
    }
}

static void gen_circles(Gen *g, FILE *f, size_t n)
{
    fprintf(f, "x0,x1,y0\n");
    for (size_t i = 0; i < n; i++) {
        double t = uniform(g, 0.0, 2.0 * PI);
        int label = (int)(i % 2);
        double r = label ? 0.5 : 1.0;
        row_binary(g, f, r * cos(t), r * sin(t), label);
    }
}

static void gen_regression(Gen *g, FILE *f, size_t n)
{
    fprintf(f, "x0,y0\n");
    for (size_t i = 0; i < n; i++) {
        double x = uniform(g, -1.0, 1.0);
        fprintf(f, "%.17g,%.17g\n", x, sin(PI * x) + jitter(g));
    }
}

static void gen_spiral(Gen *g, FILE *f, size_t n)
{
    fprintf(f, "x0,x1,y0,y1,y2\n");
    for (size_t i = 0; i < n; i++) {
        size_t c = i % 3;
        double t = uniform(g, 0.0, 1.0);
        double angle = (double)c * 2.0 * PI / 3.0 + 4.0 * t + jitter(g);
        fprintf(f, "%.17g,%.17g,%d,%d,%d\n", t * cos(angle), t * sin(angle), c == 0, c == 1,
                c == 2);
    }
}

typedef struct {
    const char *name;
    void (*generate)(Gen *g, FILE *f, size_t n);
    double default_noise;
} Generator;

static const Generator generators[] = {
    {"xor", gen_xor, 0.05},
    {"linear", gen_linear, 0.05},
    {"moons", gen_moons, 0.1},
    {"circles", gen_circles, 0.1},
    {"regression", gen_regression, 0.1},
    {"spiral", gen_spiral, 0.2},
};

static int usage(void)
{
    fprintf(stderr, "usage: datagen <xor|linear|moons|circles|regression|spiral> <out.csv>"
                    " [--n N] [--seed S] [--noise X]\n");
    return 1;
}

int main(int argc, char **argv)
{
    if (argc < 3) {
        return usage();
    }
    const Generator *gen = NULL;
    for (size_t k = 0; k < sizeof generators / sizeof generators[0]; k++) {
        if (strcmp(argv[1], generators[k].name) == 0) {
            gen = &generators[k];
        }
    }
    if (gen == NULL) {
        return usage();
    }

    unsigned long long n = 1000, seed = 1;
    double noise = gen->default_noise;
    for (int i = 3; i + 1 < argc; i += 2) {
        char *end;
        if (strcmp(argv[i], "--n") == 0) {
            n = strtoull(argv[i + 1], &end, 10);
        } else if (strcmp(argv[i], "--seed") == 0) {
            seed = strtoull(argv[i + 1], &end, 10);
        } else if (strcmp(argv[i], "--noise") == 0) {
            noise = strtod(argv[i + 1], &end);
        } else {
            return usage();
        }
        if (*end != '\0' || argv[i + 1][0] == '-') {
            return usage();
        }
    }
    if (argc % 2 == 0 || n == 0 || !(noise >= 0.0)) {
        return usage();
    }

    FILE *f = fopen(argv[2], "w");
    if (f == NULL) {
        perror(argv[2]);
        return 2;
    }
    Gen g;
    rng_seed(&g.rng, seed);
    g.noise = noise;
    gen->generate(&g, f, (size_t)n);
    if (fclose(f) != 0) {
        perror(argv[2]);
        return 2;
    }
    return 0;
}
