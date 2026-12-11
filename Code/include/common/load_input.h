#pragma once

#include "common.h"

/* Ground-truth labels of the image loaded last, read by the output actors. */
extern int g_cifar_label;
extern int g_cifar_coarse_label;

/* Next CIFAR-10/100 test image as a normalised CHW float32 tensor (3x32x32). */
void load_cifar_image(IN int InputSize, OUT float *output);

/* Next ImageNet validation image (3x224x224, or 3x112x112 when InputSize is 37632). */
void load_img_net_image(IN int InputSize, OUT float *output);

/* Next ImageNet image at 224x224 (`output`) and 2x average-pooled at 112x112
 * (`output_down`, the policy-network input). InputSize is 150528 / 4. */
void load_img_net_image_dual(IN int InputSize, OUT float *output, OUT float *output_down);
