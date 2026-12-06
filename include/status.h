#ifndef NN_STATUS_H
#define NN_STATUS_H

typedef enum {
    NN_OK = 0,
    NN_ERR_INVALID,
    NN_ERR_ALLOC,
    NN_ERR_DIVERGED,
    NN_ERR_IO,
    NN_ERR_FORMAT
} NnStatus;

const char *nn_status_string(NnStatus status);

#endif
