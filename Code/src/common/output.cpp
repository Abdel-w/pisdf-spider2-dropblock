/**
 * output.cpp  -  Classification result actor for CIFAR-10 / CIFAR-100
 *
 * Takes the argmax of the final class scores, compares it with the ground-truth
 * label recorded by image_loader.cpp and prints the running totals.
 *
 * Config param (IN int): OutputSize, number of classes (10 or 100).
 * Data input           : input [OutputSize], class scores.
 */

#include <stdio.h>
#include "common.h"
#include "output.h"

static int nb_pred = 0;
static int nb_pred_correct = 0;

void print_result(
    IN int   OutputSize,
    IN float *input)
{
    if (!input || OutputSize <= 0) {
        fprintf(stderr, "ERROR: print_result: invalid input\n");
        return;
    }

    int best = 0;
    for (int i = 1; i < OutputSize; i++)
        if (input[i] > input[best])
            best = i;

    nb_pred++;
    if (g_cifar_label >= 0 && best == g_cifar_label)
        nb_pred_correct++;

    printf("\n image count = %d ; correct predections = %d\n\n", nb_pred, nb_pred_correct);
    printf("\n══════════════════════════════════════════════════════════\n\n");
}
