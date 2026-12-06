#include "alloc.h"

#include <stdbool.h>
#include <stdlib.h>

static long allocs_until_failure = -1;

void nn_alloc_fail_after(long n)
{
    allocs_until_failure = n;
}

static bool should_fail(void)
{
    if (allocs_until_failure == 0) {
        return true;
    }
    if (allocs_until_failure > 0) {
        allocs_until_failure--;
    }
    return false;
}

void *nn_calloc(size_t count, size_t size)
{
    return should_fail() ? NULL : calloc(count, size);
}

void *nn_realloc(void *ptr, size_t size)
{
    return should_fail() ? NULL : realloc(ptr, size);
}
