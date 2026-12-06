#include "status.h"

const char *nn_status_string(NnStatus status)
{
    switch (status) {
    case NN_OK:
        return "ok";
    case NN_ERR_INVALID:
        return "invalid argument or configuration";
    case NN_ERR_ALLOC:
        return "out of memory";
    case NN_ERR_DIVERGED:
        return "training diverged (loss is no longer finite)";
    case NN_ERR_IO:
        return "file could not be opened or read";
    case NN_ERR_FORMAT:
        return "malformed file";
    }
    return "unknown error";
}
