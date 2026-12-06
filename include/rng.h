#ifndef NN_RNG_H
#define NN_RNG_H

#include <stddef.h>
#include <stdint.h>

typedef struct {
    uint64_t state;
    uint64_t inc;
} Rng;

void rng_seed(Rng *rng, uint64_t seed);
uint32_t rng_next_u32(Rng *rng);
double rng_uniform(Rng *rng);   /* in [0, 1) */
double rng_normal(Rng *rng);
uint32_t rng_below(Rng *rng, uint32_t bound);
void rng_shuffle(Rng *rng, size_t *items, size_t n);

#endif
