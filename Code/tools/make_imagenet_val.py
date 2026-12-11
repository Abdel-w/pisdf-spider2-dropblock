#!/usr/bin/env python3
"""Build dat/imagenet_val.bin, the ImageNet validation set in the record format read by
src/common/imagenet_loader.cpp:

    one record per image = int32 label (little endian) + uint8[3][224][224] (CHW, RGB)
    150532 bytes per record, no header, 50000 records (7.5 GB)

Images are resized (shorter side to 256, bilinear) and centre-cropped to 224x224, the
standard evaluation pre-processing. Normalisation (mean/std) is done at run time.

Records follow the original ILSVRC2012_val_00000001 ... 00050000 order, which is the order of
the validation images sorted by file name. The label is the index of the class folder
in sorted order (the usual 0..999 index of ImageNet classifiers, and the line number in
dat/imagenet_classes.txt).

Input: the validation set arranged in one folder per class,

    <val>/n01440764/ILSVRC2012_val_00000293.JPEG
    <val>/n01443537/ILSVRC2012_val_00000236.JPEG   ...

(the layout produced by the usual "valprep" scripts of the PyTorch ImageNet example).

usage: make_imagenet_val.py <val dir> [-o Code/dat/imagenet_val.bin] [--limit N]
requires: numpy, Pillow
"""
import argparse
import os
import struct
import sys

import numpy as np
from PIL import Image

RESIZE, CROP = 256, 224


def preprocess(path):
    img = Image.open(path).convert("RGB")
    w, h = img.size
    scale = RESIZE / min(w, h)
    img = img.resize((max(RESIZE, round(w * scale)), max(RESIZE, round(h * scale))), Image.BILINEAR)
    w, h = img.size
    left, top = (w - CROP) // 2, (h - CROP) // 2
    img = img.crop((left, top, left + CROP, top + CROP))
    return np.asarray(img, dtype=np.uint8).transpose(2, 0, 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("val_dir")
    ap.add_argument("-o", "--output", default="imagenet_val.bin")
    ap.add_argument("--limit", type=int, help="only the first N images (for tests)")
    a = ap.parse_args()

    classes = sorted(d for d in os.listdir(a.val_dir) if os.path.isdir(os.path.join(a.val_dir, d)))
    if len(classes) != 1000:
        sys.exit(f"{a.val_dir}: expected 1000 class folders, found {len(classes)}")
    samples = [(f, label) for label, c in enumerate(classes)
               for f in os.listdir(os.path.join(a.val_dir, c))]
    samples = [(os.path.join(a.val_dir, classes[label], f), label)
               for f, label in sorted(samples, key=lambda s: s[0])]
    if a.limit:
        samples = samples[:a.limit]

    with open(a.output, "wb") as out:
        for i, (path, label) in enumerate(samples):
            out.write(struct.pack("<i", label))
            out.write(np.ascontiguousarray(preprocess(path)).tobytes())
            if (i + 1) % 1000 == 0:
                print(f"{i + 1}/{len(samples)}", file=sys.stderr, flush=True)
    print(f"{len(samples)} records -> {a.output}")


if __name__ == "__main__":
    main()
