#include "alloc.h"

#include <stdlib.h>

static long allocs_until_failure = -1;

void nn_alloc_fail_after(long n)
{
    allocs_until_failure = n;
}

void *nn_calloc(size_t count, size_t size)
{
    if (allocs_until_failure == 0) {
        return NULL;
    }
    if (allocs_until_failure > 0) {
        allocs_until_failure--;
    }
    return calloc(count, size);
}
