#pragma once

#include "common.h"

/* Ground-truth labels set by the image loaders. */
extern int g_cifar_label;
extern int g_cifar_coarse_label;

/* Prints the running count of images and correct top-1 predictions (CIFAR). */
void print_result(IN int OutputSize, IN float *input);

/* Same for ImageNet, with top-1 and top-5. */
void print_img_net_result(IN int OutputSize, IN float *input);
