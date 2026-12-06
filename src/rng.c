#include "rng.h"

#include <math.h>

#define RNG_STREAM 54u
#define TWO_PI 6.283185307179586

void rng_seed(Rng *rng, uint64_t seed)
{
    rng->state = 0u;
    rng->inc = (RNG_STREAM << 1u) | 1u;
    rng_next_u32(rng);
    rng->state += seed;
    rng_next_u32(rng);
}

uint32_t rng_next_u32(Rng *rng)
{
    uint64_t old = rng->state;
    rng->state = old * 6364136223846793005ULL + rng->inc;
    uint32_t xorshifted = (uint32_t)(((old >> 18u) ^ old) >> 27u);
    uint32_t rot = (uint32_t)(old >> 59u);
    return (xorshifted >> rot) | (xorshifted << ((32u - rot) & 31u));
}

double rng_uniform(Rng *rng)
{
    return (double)rng_next_u32(rng) / 4294967296.0;
}

double rng_normal(Rng *rng)
{
    double u1 = 1.0 - rng_uniform(rng);
    double u2 = rng_uniform(rng);
    return sqrt(-2.0 * log(u1)) * cos(TWO_PI * u2);
}

uint32_t rng_below(Rng *rng, uint32_t bound)
{
    uint32_t threshold = (0u - bound) % bound;
    for (;;) {
        uint32_t r = rng_next_u32(rng);
        if (r >= threshold) {
            return r % bound;
        }
    }
}

void rng_shuffle(Rng *rng, size_t *items, size_t n)
{
    for (size_t i = n; i > 1; i--) {
        size_t j = rng_below(rng, (uint32_t)i);
        size_t tmp = items[i - 1];
        items[i - 1] = items[j];
        items[j] = tmp;
    }
}
