#pragma once

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include "common.h"

/* Reads `size` bytes at byte `offset` of the static model (or backbone)
 * weights file / of the policy-network weights file. */
void loadWeights(int offset, int size, void *output);
void loadWeights_p(int offset, int size, void *output);
