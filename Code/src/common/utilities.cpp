#include <stdint.h>
#include <stdio.h>
#include "utilities.h"

#define KEEP_THRESHOLD 0.5f

/* Applies the threshold to the n policy outputs, and prints the running total of kept
 * blocks and the per-image decision vector (both are parsed by the profiling scripts). */
static void apply_threshold(const float *input, int64_t *const *keep, int n)
{
    static int64_t total_kept = 0;
    static int64_t iteration  = 0;

    for (int i = 0; i < n; i++) {
        *keep[i] = input[i] >= KEEP_THRESHOLD ? 1 : 0;
        total_kept += *keep[i];
    }
    printf("iter %ld, Sum of keep values: %ld\n", (long) iteration++, (long) total_kept);
    printf("keep values:");
    for (int i = 0; i < n; i++)
        printf(" %ld", (long) *keep[i]);
    printf("\n");
}

void policyNet_R32_C10(float *input, int64_t *keep_0, int64_t *keep_1, int64_t *keep_2, int64_t *keep_3,
    int64_t *keep_4, int64_t *keep_5, int64_t *keep_6, int64_t *keep_7, int64_t *keep_8, int64_t *keep_9,
    int64_t *keep_10, int64_t *keep_11, int64_t *keep_12, int64_t *keep_13, int64_t *keep_14)
{
    int64_t *const keep[15] = {
        keep_0, keep_1, keep_2, keep_3, keep_4, keep_5, keep_6, keep_7, keep_8, keep_9, keep_10,
        keep_11, keep_12, keep_13, keep_14,
    };
    apply_threshold(input, keep, 15);
}

void policyNet_R110_C10(float *input, int64_t *keep_0, int64_t *keep_1, int64_t *keep_2, int64_t *keep_3,
    int64_t *keep_4, int64_t *keep_5, int64_t *keep_6, int64_t *keep_7, int64_t *keep_8, int64_t *keep_9,
    int64_t *keep_10, int64_t *keep_11, int64_t *keep_12, int64_t *keep_13, int64_t *keep_14, int64_t *keep_15,
    int64_t *keep_16, int64_t *keep_17, int64_t *keep_18, int64_t *keep_19, int64_t *keep_20, int64_t *keep_21,
    int64_t *keep_22, int64_t *keep_23, int64_t *keep_24, int64_t *keep_25, int64_t *keep_26, int64_t *keep_27,
    int64_t *keep_28, int64_t *keep_29, int64_t *keep_30, int64_t *keep_31, int64_t *keep_32, int64_t *keep_33,
    int64_t *keep_34, int64_t *keep_35, int64_t *keep_36, int64_t *keep_37, int64_t *keep_38, int64_t *keep_39,
    int64_t *keep_40, int64_t *keep_41, int64_t *keep_42, int64_t *keep_43, int64_t *keep_44, int64_t *keep_45,
    int64_t *keep_46, int64_t *keep_47, int64_t *keep_48, int64_t *keep_49, int64_t *keep_50, int64_t *keep_51,
    int64_t *keep_52, int64_t *keep_53)
{
    int64_t *const keep[54] = {
        keep_0, keep_1, keep_2, keep_3, keep_4, keep_5, keep_6, keep_7, keep_8, keep_9, keep_10,
        keep_11, keep_12, keep_13, keep_14, keep_15, keep_16, keep_17, keep_18, keep_19, keep_20,
        keep_21, keep_22, keep_23, keep_24, keep_25, keep_26, keep_27, keep_28, keep_29, keep_30,
        keep_31, keep_32, keep_33, keep_34, keep_35, keep_36, keep_37, keep_38, keep_39, keep_40,
        keep_41, keep_42, keep_43, keep_44, keep_45, keep_46, keep_47, keep_48, keep_49, keep_50,
        keep_51, keep_52, keep_53,
    };
    apply_threshold(input, keep, 54);
}

void policyNet_R101_imgnNet(float *input, int64_t *keep_0, int64_t *keep_1, int64_t *keep_2, int64_t *keep_3,
    int64_t *keep_4, int64_t *keep_5, int64_t *keep_6, int64_t *keep_7, int64_t *keep_8, int64_t *keep_9,
    int64_t *keep_10, int64_t *keep_11, int64_t *keep_12, int64_t *keep_13, int64_t *keep_14, int64_t *keep_15,
    int64_t *keep_16, int64_t *keep_17, int64_t *keep_18, int64_t *keep_19, int64_t *keep_20, int64_t *keep_21,
    int64_t *keep_22, int64_t *keep_23, int64_t *keep_24, int64_t *keep_25, int64_t *keep_26, int64_t *keep_27,
    int64_t *keep_28, int64_t *keep_29, int64_t *keep_30, int64_t *keep_31, int64_t *keep_32)
{
    int64_t *const keep[33] = {
        keep_0, keep_1, keep_2, keep_3, keep_4, keep_5, keep_6, keep_7, keep_8, keep_9, keep_10,
        keep_11, keep_12, keep_13, keep_14, keep_15, keep_16, keep_17, keep_18, keep_19, keep_20,
        keep_21, keep_22, keep_23, keep_24, keep_25, keep_26, keep_27, keep_28, keep_29, keep_30,
        keep_31, keep_32,
    };
    apply_threshold(input, keep, 33);
}
