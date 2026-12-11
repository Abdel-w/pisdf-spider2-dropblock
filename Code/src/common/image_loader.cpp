/**
 * image_loader.cpp  -  CIFAR-10 / CIFAR-100 test-set loader (actor load_cifar_image)
 *
 * Each call writes the next test image as a normalised CHW float32 tensor
 * (3x32x32 = 3072 floats) and records its ground-truth label in g_cifar_label.
 * Images are served in file order and wrap around after 10000.
 *
 * Binary formats (the standard CIFAR "binary version"):
 *   CIFAR-10  (test_batch.bin): 1 label byte             + 3072 pixel bytes (R, G, B planes)
 *   CIFAR-100 (test.bin)      : 1 coarse + 1 fine label  + 3072 pixel bytes
 *
 * Pre-processing depends on how each checkpoint was trained:
 *   CIFAR_RAW_INPUT = 0 : (x/255 - mean[c]) / std[c]   (ResNet-32 / CIFAR-10)
 *   CIFAR_RAW_INPUT = 1 : x/255                        (all other CIFAR checkpoints)
 *
 * Configuration: the macros below are set by CMake from MODEL_NAME and can be
 * overridden at run time by the environment variables of the same name.
 *   CIFAR_VARIANT    10 or 100
 *   CIFAR_RAW_INPUT  0 or 1
 *   CIFAR_FILE       path of the dataset binary file
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "common.h"
#include "load_input.h"

#ifndef CIFAR10_BINARY_FILE
#  error "CIFAR10_BINARY_FILE must be defined (CMake does it)"
#endif
#ifndef CIFAR100_BINARY_FILE
#  error "CIFAR100_BINARY_FILE must be defined (CMake does it)"
#endif

#ifndef CIFAR_VARIANT
#  define CIFAR_VARIANT 10
#endif
#ifndef CIFAR_RAW_INPUT
#  define CIFAR_RAW_INPUT 0
#endif

static int CIFAR_IMAGE_INDEX = 1;  /* zero-based index of the next image */

/* CIFAR image dimensions */
#define CIFAR_CHANNELS 3
#define CIFAR_HEIGHT   32
#define CIFAR_WIDTH    32
#define CIFAR_PIXELS   (CIFAR_CHANNELS * CIFAR_HEIGHT * CIFAR_WIDTH)  /* 3072 */

/* Per-channel normalisation constants, per dataset (standard values) */
static const float CIFAR10_MEAN[3]  = { 0.4914f, 0.4822f, 0.4465f };
static const float CIFAR10_STD[3]   = { 0.2470f, 0.2435f, 0.2616f };
static const float CIFAR100_MEAN[3] = { 0.5071f, 0.4865f, 0.4409f };
static const float CIFAR100_STD[3]  = { 0.2673f, 0.2564f, 0.2762f };

/* Run-time configuration, resolved once: environment variable, else compile-time default. */
typedef struct {
    int         variant;      /* 10 or 100 */
    int         raw_input;    /* 1 = skip mean/std */
    const char *file;         /* dataset path */
    const float *mean, *stdv; /* per-dataset constants */
} cifar_cfg_t;

static const cifar_cfg_t *cifar_cfg(void)
{
    static cifar_cfg_t cfg;
    static int ready = 0;
    if (!ready) {
        const char *e;
        cfg.variant   = (e = getenv("CIFAR_VARIANT"))   ? atoi(e) : CIFAR_VARIANT;
        cfg.raw_input = (e = getenv("CIFAR_RAW_INPUT")) ? atoi(e) : CIFAR_RAW_INPUT;
        if (cfg.variant != 100) cfg.variant = 10;
        cfg.file = (cfg.variant == 100) ? CIFAR100_BINARY_FILE
                                        : CIFAR10_BINARY_FILE;
        if ((e = getenv("CIFAR_FILE")) != NULL && e[0] != '\0') cfg.file = e;
        cfg.mean = (cfg.variant == 100) ? CIFAR100_MEAN : CIFAR10_MEAN;
        cfg.stdv = (cfg.variant == 100) ? CIFAR100_STD  : CIFAR10_STD;
        fprintf(stderr,
            "[image_loader] CIFAR-%d  raw_input=%d  file=%s\n",
            cfg.variant, cfg.raw_input, cfg.file);
        ready = 1;
    }
    return &cfg;
}

/* Global: ground-truth label for the loaded image (read by output actor)   */
int g_cifar_label        = -1;   /* fine label (or only label for CIFAR-10) */
int g_cifar_coarse_label = -1;   /* coarse label (CIFAR-100 only)           */

void load_cifar_image(
    IN int    InputSize,
    OUT float *output)
{
    if (InputSize != CIFAR_PIXELS) {
        fprintf(stderr,
            "ERROR: load_cifar_image: expected InputSize=%d (3×32×32), got %d\n",
            CIFAR_PIXELS, InputSize);
        return;
    }

    const cifar_cfg_t *cfg = cifar_cfg();

    /* CIFAR-100 records carry two label bytes (coarse + fine). */
    const int label_bytes  = (cfg->variant == 100) ? 2 : 1;
    const int record_bytes = label_bytes + CIFAR_PIXELS;

    FILE *fp = fopen(cfg->file, "rb");
    if (!fp) {
        fprintf(stderr, "ERROR: Cannot open CIFAR file: %s\n", cfg->file);
        return;
    }

    /* Seek to the requested record */
    long offset = (long)CIFAR_IMAGE_INDEX * record_bytes;
    if (fseek(fp, offset, SEEK_SET) != 0) {
        fprintf(stderr, "ERROR: Cannot seek to image index %d in %s\n",
                CIFAR_IMAGE_INDEX, cfg->file);
        fclose(fp);
        return;
    }

    /* Read label bytes */
    unsigned char label_buf[2] = {0, 0};
    if (fread(label_buf, 1, (size_t)label_bytes, fp) != (size_t)label_bytes) {
        fprintf(stderr, "ERROR: Failed to read label bytes\n");
        fclose(fp);
        return;
    }

    if (cfg->variant == 100) {
        g_cifar_coarse_label = label_buf[0];
        g_cifar_label        = label_buf[1];   /* fine label = class index */
    } else {
        g_cifar_label        = label_buf[0];
        g_cifar_coarse_label = -1;
    }

    /* Read pixel bytes */
    unsigned char pixels[CIFAR_PIXELS];
    if (fread(pixels, 1, CIFAR_PIXELS, fp) != CIFAR_PIXELS) {
        fprintf(stderr, "ERROR: Failed to read pixel data for image %d\n",
                CIFAR_IMAGE_INDEX);
        fclose(fp);
        return;
    }
    fclose(fp);

    /* Normalise and write to output buffer */
    /* CIFAR data is stored as [R-plane][G-plane][B-plane], 1024 bytes each.
     * This is already in CHW order (C=channel, H=row, W=col), which is the
     * ONNX / PyTorch standard for Conv2D input.
     * raw_input=1 (R110 checkpoints): x/255 only, no mean/std.              */
    const int plane = CIFAR_HEIGHT * CIFAR_WIDTH;   /* 1024 */
    for (int c = 0; c < CIFAR_CHANNELS; c++) {
        const float mean    = cfg->raw_input ? 0.0f : cfg->mean[c];
        const float inv_std = cfg->raw_input ? 1.0f : 1.0f / cfg->stdv[c];
        for (int i = 0; i < plane; i++) {
            float raw = (float)pixels[c * plane + i] / 255.0f;
            output[c * plane + i] = (raw - mean) * inv_std;
        }
    }

    /* Both CIFAR-10 test_batch.bin and CIFAR-100 test.bin hold 10000 records;
     * wrap so long runs don't read past EOF. */
    CIFAR_IMAGE_INDEX = (CIFAR_IMAGE_INDEX + 1) % 10000;
}
