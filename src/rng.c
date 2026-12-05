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
