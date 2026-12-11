#include "load_weights.h"

/* Weight files, set by CMake (-DSTATIC_WEIGHTS_FILE=... / -DWEIGHTS_FILE_P=...). */
#ifndef STATIC_WEIGHTS_FILE
#   error "STATIC_WEIGHTS_FILE must be defined (CMake does it from MODEL_NAME)"
#endif
#ifndef WEIGHTS_FILE_P
#   define WEIGHTS_FILE_P ""
#endif

static void readWeights(const char *path, int offset, int size, void *output)
{
    FILE *f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "[load_weights] cannot open %s\n", path);
        return;
    }
    fseek(f, offset, SEEK_SET);
    /* `size` is a byte count: the code generator passes the FIFO rate, which already is
     * num_floats * sizeof(float). */
    if (fread(output, 1, size, f) != (size_t) size)
        fprintf(stderr, "[load_weights] short read in %s (offset %d, %d bytes)\n", path, offset, size);
    fclose(f);
}

void loadWeights(int offset, int size, void *output)
{
    readWeights(STATIC_WEIGHTS_FILE, offset, size, output);
}

void loadWeights_p(int offset, int size, void *output)
{
    readWeights(WEIGHTS_FILE_P, offset, size, output);
}
