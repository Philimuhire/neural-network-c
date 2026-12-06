#ifndef NN_ALLOC_H
#define NN_ALLOC_H

#include <stddef.h>

void *nn_calloc(size_t count, size_t size);
void *nn_realloc(void *ptr, size_t size);
void nn_alloc_fail_after(long n);

#endif
