#pragma once

#include <stdint.h>
#include "common.h"

/* Policy-network decision functions (one per backbone depth). input[i] is the
 * sigmoid output of the policy network for residual block i; keep_i is set to
 * 1 (execute the block) when it reaches the threshold, 0 (skip it) otherwise. */
void policyNet_R32_C10(float *input, int64_t *keep_0, int64_t *keep_1, int64_t *keep_2, int64_t *keep_3,
    int64_t *keep_4, int64_t *keep_5, int64_t *keep_6, int64_t *keep_7, int64_t *keep_8, int64_t *keep_9,
    int64_t *keep_10, int64_t *keep_11, int64_t *keep_12, int64_t *keep_13, int64_t *keep_14);
void policyNet_R110_C10(float *input, int64_t *keep_0, int64_t *keep_1, int64_t *keep_2, int64_t *keep_3,
    int64_t *keep_4, int64_t *keep_5, int64_t *keep_6, int64_t *keep_7, int64_t *keep_8, int64_t *keep_9,
    int64_t *keep_10, int64_t *keep_11, int64_t *keep_12, int64_t *keep_13, int64_t *keep_14, int64_t *keep_15,
    int64_t *keep_16, int64_t *keep_17, int64_t *keep_18, int64_t *keep_19, int64_t *keep_20, int64_t *keep_21,
    int64_t *keep_22, int64_t *keep_23, int64_t *keep_24, int64_t *keep_25, int64_t *keep_26, int64_t *keep_27,
    int64_t *keep_28, int64_t *keep_29, int64_t *keep_30, int64_t *keep_31, int64_t *keep_32, int64_t *keep_33,
    int64_t *keep_34, int64_t *keep_35, int64_t *keep_36, int64_t *keep_37, int64_t *keep_38, int64_t *keep_39,
    int64_t *keep_40, int64_t *keep_41, int64_t *keep_42, int64_t *keep_43, int64_t *keep_44, int64_t *keep_45,
    int64_t *keep_46, int64_t *keep_47, int64_t *keep_48, int64_t *keep_49, int64_t *keep_50, int64_t *keep_51,
    int64_t *keep_52, int64_t *keep_53);
void policyNet_R101_imgnNet(float *input, int64_t *keep_0, int64_t *keep_1, int64_t *keep_2, int64_t *keep_3,
    int64_t *keep_4, int64_t *keep_5, int64_t *keep_6, int64_t *keep_7, int64_t *keep_8, int64_t *keep_9,
    int64_t *keep_10, int64_t *keep_11, int64_t *keep_12, int64_t *keep_13, int64_t *keep_14, int64_t *keep_15,
    int64_t *keep_16, int64_t *keep_17, int64_t *keep_18, int64_t *keep_19, int64_t *keep_20, int64_t *keep_21,
    int64_t *keep_22, int64_t *keep_23, int64_t *keep_24, int64_t *keep_25, int64_t *keep_26, int64_t *keep_27,
    int64_t *keep_28, int64_t *keep_29, int64_t *keep_30, int64_t *keep_31, int64_t *keep_32);
