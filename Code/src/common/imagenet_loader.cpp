/**
 * imagenet_loader.cpp  –  ImageNet (ILSVRC-2012) image loader
 *
 * Loads one preprocessed image from a flat binary dataset file and writes it
 * to output FIFO port(s) as normalised float32 tensor(s) in NCHW format
 * (batch=1 implicit). Two loader actors are provided:
 *
 *   load_img_net_image       single output. Emits the full 3x224x224 tensor
 *                            (150528 floats) OR the 2x downsampled 3x112x112
 *                            tensor (37632 floats), selected by InputSize.
 *                            Drop-in compatible with the existing RTKernel
 *                            wrapper (one IN param, one output port).
 *
 *   load_img_net_image_dual  two outputs. Emits the full 3x224x224 tensor on
 *                            `output` AND the 2x downsampled 3x112x112 tensor
 *                            on `output_down` in a single call. Use this to
 *                            feed a full-res backbone and a low-res policyNet
 *                            from one image read (BlockDrop-style).
 *
 * The downsampled tensor is produced by 2x2 average pooling of the full-res
 * normalised tensor (224 = 2*112, so the factor divides evenly). Pooling the
 * already-normalised values is equivalent to pooling raw pixels and then
 * normalising, since per-channel (mean,std) are constant over the plane.
 *
 * ─────────────────────────────────────────────────────────
 * On-disk binary format (produced by tools/make_imagenet_val.py)
 * ─────────────────────────────────────────────────────────
 *   Each record = int32 label (4 bytes, little-endian)
 *               + uint8[3*224*224] pixels, CHW, RGB, already
 *                 Resize(256) + CenterCrop(224) preprocessed.
 *   Total = 4 + 150528 = 150532 bytes per record.
 *   No header.  50 000 records for the full ILSVRC-2012 val set.
 *
 * ─────────────────────────────────────────────────────────
 * Normalisation (standard torchvision / BlockDrop preprocessing):
 *   mean = [0.485, 0.456, 0.406]
 *   std  = [0.229, 0.224, 0.225]
 *   pixel_norm = (pixel_raw / 255.0 - mean[c]) / std[c]
 *
 * ─────────────────────────────────────────────────────────
 * Configuration:
 *   IMAGENET_BINARY_FILE  – macro, default path of the binary dataset file (set by CMake);
 *                           the environment variable IMAGENET_FILE overrides it at run time
 *   IMAGENET_NUM_RECORDS  – macro, total records in the file (default 50000)
 *
 * Also writes the ground-truth label to a global variable so the output
 * actor can print it alongside the predicted class.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include "common.h"
#include "load_input.h"

/* ── Compile-time configuration ─────────────────────────────────────────── */
#ifndef IMAGENET_BINARY_FILE
#  error "IMAGENET_BINARY_FILE must be defined (CMake does it)"
#endif

#ifndef IMAGENET_NUM_RECORDS
#  define IMAGENET_NUM_RECORDS 50000
#endif

static int IMAGENET_IMAGE_INDEX = 0;   /* zero-based index of the next image */

static const char *imagenet_file(void)
{
    const char *e = getenv("IMAGENET_FILE");
    return (e && e[0]) ? e : IMAGENET_BINARY_FILE;
}

/* ImageNet input dimensions (ResNet-101 expects 224x224 RGB) */
#define IMAGENET_CHANNELS 3
#define IMAGENET_HEIGHT   224
#define IMAGENET_WIDTH    224
#define IMAGENET_PIXELS   (IMAGENET_CHANNELS * IMAGENET_HEIGHT * IMAGENET_WIDTH) /* 150528 */

/* Downsampled (2x) dimensions */
#define IMAGENET_DOWN_FACTOR 2
#define IMAGENET_DOWN_HEIGHT (IMAGENET_HEIGHT / IMAGENET_DOWN_FACTOR)            /* 112 */
#define IMAGENET_DOWN_WIDTH  (IMAGENET_WIDTH  / IMAGENET_DOWN_FACTOR)           /* 112 */
#define IMAGENET_DOWN_PIXELS (IMAGENET_CHANNELS * IMAGENET_DOWN_HEIGHT * IMAGENET_DOWN_WIDTH) /* 37632 */

/* Per-channel normalisation constants (standard ImageNet) */
static const float IMAGENET_MEAN[3] = { 0.485f, 0.456f, 0.406f };
static const float IMAGENET_STD[3]  = { 0.229f, 0.224f, 0.225f };

/* Ground-truth label for the loaded image (read by imagenet_output.cpp) */
int g_imagenet_label = -1;

/* =========================================================================
 * Internal helpers (file-local)
 * ========================================================================= */

/* Reads the next record, normalises it, and writes the full-resolution CHW
 * float32 tensor into out224[IMAGENET_PIXELS]. Updates g_imagenet_label and
 * advances IMAGENET_IMAGE_INDEX. Returns 0 on success, non-zero on error. */
static int imagenet_read_normalised_224(OUT float *out224)
{
    const long record_bytes = (long)sizeof(int32_t) + (long)IMAGENET_PIXELS;

    FILE *fp = fopen(imagenet_file(), "rb");
    if (!fp) {
        fprintf(stderr, "ERROR: Cannot open ImageNet file: %s\n",
                imagenet_file());
        return 1;
    }

    /* Seek to the requested record */
    long offset = (long)IMAGENET_IMAGE_INDEX * record_bytes;
    if (fseek(fp, offset, SEEK_SET) != 0) {
        fprintf(stderr, "ERROR: Cannot seek to image index %d in %s\n",
                IMAGENET_IMAGE_INDEX, imagenet_file());
        fclose(fp);
        return 1;
    }

    /* ── Read label (int32 little-endian) ──────────────────────────────── */
    int32_t label = -1;
    if (fread(&label, sizeof(int32_t), 1, fp) != 1) {
        fprintf(stderr, "ERROR: Failed to read label for image %d\n",
                IMAGENET_IMAGE_INDEX);
        fclose(fp);
        return 1;
    }
    g_imagenet_label = (int)label;

    /* ── Read pixel bytes ─────────────────────────────────────────────── */
    /* Allocate on the heap — 150 KB is too large for a typical stack frame. */
    unsigned char *pixels =
        (unsigned char *)malloc((size_t)IMAGENET_PIXELS);
    if (!pixels) {
        fprintf(stderr, "ERROR: Out of memory reading image %d\n",
                IMAGENET_IMAGE_INDEX);
        fclose(fp);
        return 1;
    }
    if (fread(pixels, 1, (size_t)IMAGENET_PIXELS, fp)
        != (size_t)IMAGENET_PIXELS) {
        fprintf(stderr, "ERROR: Failed to read pixel data for image %d\n",
                IMAGENET_IMAGE_INDEX);
        free(pixels);
        fclose(fp);
        return 1;
    }
    fclose(fp);

    /* ── Normalise full-resolution output ─────────────────────────────── */
    /* File layout is already CHW: [R-plane][G-plane][B-plane], 224*224 each,
     * which is the ONNX / PyTorch standard for Conv2D input.                 */
    const int plane = IMAGENET_HEIGHT * IMAGENET_WIDTH;  /* 50176 */
    for (int c = 0; c < IMAGENET_CHANNELS; c++) {
        float inv_std = 1.0f / IMAGENET_STD[c];
        for (int i = 0; i < plane; i++) {
            float raw = (float)pixels[c * plane + i] / 255.0f;
            out224[c * plane + i] = (raw - IMAGENET_MEAN[c]) * inv_std;
        }
    }
    free(pixels);

    IMAGENET_IMAGE_INDEX = (IMAGENET_IMAGE_INDEX + 1) % IMAGENET_NUM_RECORDS;
    return 0;
}

/* 2x2 average-pools a full-res CHW tensor (in224[IMAGENET_PIXELS]) into a
 * downsampled CHW tensor (out112[IMAGENET_DOWN_PIXELS]). Each output pixel is
 * the mean of the corresponding 2x2 input block; CHW layout is preserved. */
static void imagenet_avgpool_2x2(IN const float *in224, OUT float *out112)
{
    const int plane      = IMAGENET_HEIGHT * IMAGENET_WIDTH;            /* 50176 */
    const int down_plane = IMAGENET_DOWN_HEIGHT * IMAGENET_DOWN_WIDTH;  /* 12544 */

    for (int c = 0; c < IMAGENET_CHANNELS; c++) {
        const float *in_c  = in224  + (size_t)c * plane;
        float       *out_c = out112 + (size_t)c * down_plane;
        for (int oy = 0; oy < IMAGENET_DOWN_HEIGHT; oy++) {
            const int iy = oy * IMAGENET_DOWN_FACTOR;
            const float *row0 = in_c + (size_t)(iy    ) * IMAGENET_WIDTH;
            const float *row1 = in_c + (size_t)(iy + 1) * IMAGENET_WIDTH;
            for (int ox = 0; ox < IMAGENET_DOWN_WIDTH; ox++) {
                const int ix = ox * IMAGENET_DOWN_FACTOR;
                float sum = row0[ix] + row0[ix + 1]
                          + row1[ix] + row1[ix + 1];
                out_c[oy * IMAGENET_DOWN_WIDTH + ox] = sum * 0.25f;
            }
        }
    }
}

/* =========================================================================
 * load_img_net_image   (single output — drop-in for the existing wrapper)
 *
 * InputSize == 150528 (3x224x224)  -> writes the full-resolution image.
 * InputSize ==  37632 (3x112x112)  -> writes the 2x downsampled image.
 * ========================================================================= */
void load_img_net_image(
    IN  int    InputSize,
    OUT float *output)
{
    if (InputSize == IMAGENET_PIXELS) {
        /* Full resolution: normalise straight into the output buffer. */
        imagenet_read_normalised_224(output);
    } else if (InputSize == IMAGENET_DOWN_PIXELS) {
        /* Downsampled: normalise into a scratch 224 buffer, then pool. */
        float *full = (float *)malloc((size_t)IMAGENET_PIXELS * sizeof(float));
        if (!full) {
            fprintf(stderr, "ERROR: Out of memory (scratch) image %d\n",
                    IMAGENET_IMAGE_INDEX);
            return;
        }
        if (imagenet_read_normalised_224(full) == 0) {
            imagenet_avgpool_2x2(full, output);
        }
        free(full);
    } else {
        fprintf(stderr,
            "ERROR: load_img_net_image: InputSize must be %d (224x224) or "
            "%d (112x112), got %d\n",
            IMAGENET_PIXELS, IMAGENET_DOWN_PIXELS, InputSize);
    }
}

/* =========================================================================
 * load_img_net_image_dual   (two outputs in one call)
 *
 *   output      [150528] – normalised float32 CHW image, 224x224
 *   output_down [ 37632] – normalised float32 CHW image, 112x112 (2x pooled)
 * ========================================================================= */
void load_img_net_image_dual(
    IN  int    InputSize,
    OUT float *output,
    OUT float *output_down)
{
    if (InputSize*4 != IMAGENET_PIXELS) {
        fprintf(stderr,
            "ERROR: load_img_net_image_dual: expected InputSize=%d (3x224x224), got %d\n",
            IMAGENET_PIXELS, InputSize);
        return;
    }
    if (imagenet_read_normalised_224(output) != 0) {
        return;  /* error already reported */
    }
    imagenet_avgpool_2x2(output, output_down);
}
