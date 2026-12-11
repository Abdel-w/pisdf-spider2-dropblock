/**
 * imagenet_output.cpp  –  Classification result writer for ImageNet
 *
 * Reads the final softmax (or logit) vector from the last actor's output
 * FIFO (1000 class scores for ResNet-101 / ImageNet), finds the top-K, and
 * prints a formatted classification report to stdout. The ground-truth
 * label (written by imagenet_loader.cpp) is displayed when available.
 *
 * The class names (dat/imagenet_classes.txt, one per line, in label order) are
 * loaded lazily on the first call.
 *
 * Config params (IN int):
 *   OutputSize – number of output classes (1000 for ImageNet)
 *
 * Data input : input_0 [OutputSize] – class scores / probabilities
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "common.h"
#include "output.h"

/* Ground-truth label set by imagenet_loader.cpp */
extern int g_imagenet_label;

#ifndef IMAGENET_CLASSES_FILE
#  error "IMAGENET_CLASSES_FILE must be defined (CMake does it)"
#endif

#define IMAGENET_NUM_CLASSES 1000

/* Lazily-loaded class name table */
static char  *g_imagenet_classes[IMAGENET_NUM_CLASSES] = { 0 };
static int    g_imagenet_classes_loaded = 0;

static void load_imagenet_classes(void)
{
    if (g_imagenet_classes_loaded) return;
    g_imagenet_classes_loaded = 1;   /* attempt once, even on failure */

    FILE *fp = fopen(IMAGENET_CLASSES_FILE, "r");
    if (!fp) {
        fprintf(stderr,
            "[output] WARNING: could not open %s  (class names disabled)\n",
            IMAGENET_CLASSES_FILE);
        return;
    }

    char line[512];
    int  idx = 0;
    while (idx < IMAGENET_NUM_CLASSES && fgets(line, sizeof(line), fp)) {
        size_t n = strlen(line);
        while (n > 0 && (line[n - 1] == '\n' || line[n - 1] == '\r'))
            line[--n] = '\0';
        g_imagenet_classes[idx] = strdup(line);
        idx++;
    }
    fclose(fp);

    if (idx != IMAGENET_NUM_CLASSES) {
        fprintf(stderr,
            "[output] WARNING: expected %d class names, got %d from %s\n",
            IMAGENET_NUM_CLASSES, idx, IMAGENET_CLASSES_FILE);
    }
}

static const char *imagenet_name(int idx)
{
    if (idx < 0 || idx >= IMAGENET_NUM_CLASSES) return "?";
    return g_imagenet_classes[idx] ? g_imagenet_classes[idx] : "?";
}

/* Accuracy counters */
static int nb_pred              = 0;
static int nb_pred_correct_top1 = 0;
static int nb_pred_correct_top5 = 0;

/* Helper: find the next-largest value index (simple selection) */
static int argmax_excluding(const float *v, int n, const int *excluded, int nex)
{
    int   best     = -1;
    float best_val = -1e38f;
    for (int i = 0; i < n; i++) {
        int skip = 0;
        for (int j = 0; j < nex; j++)
            if (excluded[j] == i) { skip = 1; break; }
        if (!skip && v[i] > best_val) {
            best_val = v[i];
            best     = i;
        }
    }
    return best;
}

/* =========================================================================
 * print_img_net_result
 *
 * Config params : OutputSize (int) – number of output classes  (1000)
 * Data input    : input [OutputSize] – class probabilities / logits
 * ========================================================================= */
void print_img_net_result(
    IN int   OutputSize,
    IN float *input_0)
{
    if (!input_0 || OutputSize <= 0) {
        fprintf(stderr, "ERROR: print_result: invalid input\n");
        return;
    }

    load_imagenet_classes();

    /* Find top-K predictions */
#define TOP_K 5
    int top[TOP_K];
    int found = 0;
    for (int t = 0; t < TOP_K && t < OutputSize; t++) {
        top[t] = argmax_excluding(input_0, OutputSize, top, found);
        found++;
    }

    /* Correctness check (top-1 and top-5) ─────────────────────────── */
    nb_pred++;
    if (g_imagenet_label >= 0) {
        int correct_top1 = (top[0] == g_imagenet_label);
        int correct_top5 = 0;
        for (int t = 0; t < found; t++)
            if (top[t] == g_imagenet_label) { correct_top5 = 1; break; }
        if (correct_top1) nb_pred_correct_top1++;
        if (correct_top5) nb_pred_correct_top5++;
    }

    printf("\n  images = %d   top-1 = %d (%.2f%%)   top-5 = %d (%.2f%%)\n\n",
           nb_pred,
           nb_pred_correct_top1,
           100.0 * nb_pred_correct_top1 / (double)nb_pred,
           nb_pred_correct_top5,
           100.0 * nb_pred_correct_top5 / (double)nb_pred);
    printf("==========================================================\n\n");
}
