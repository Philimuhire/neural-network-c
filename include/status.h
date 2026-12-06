#ifndef NN_STATUS_H
#define NN_STATUS_H

typedef enum {
    NN_OK = 0,
    NN_ERR_INVALID,
    NN_ERR_ALLOC,
    NN_ERR_DIVERGED
} NnStatus;

#endif
