# Data

| file | content | in the repository |
|---|---|---|
| `fused/<model>_weights.bin` | float32 weights of every model, in the order the PiSDF graph reads them | no, `tools/get_weights.sh` (checksums in `fused/SHA256SUMS`) |
| `imagenet_classes.txt` | the 1000 ImageNet class names | yes |
| `test_batch.bin` | CIFAR-10 test set, 10000 records | no, `tools/get_cifar.sh` |
| `test.bin` | CIFAR-100 test set, 10000 records | no, `tools/get_cifar.sh` |
| `imagenet_val.bin` | ImageNet validation set, 50000 records, 7.5 GB | no, `tools/make_imagenet_val.py` |

## Weights

One file per graph:

| network | static graph | dynamic graph: backbone | dynamic graph: policy network |
|---|---|---|---|
| ResNet-32 / CIFAR-10 | `R32_C10_FUSED_STATIC` | `R32_C10_G5_FUSED_B` | `R32_C10_G5_FUSED_P` |
| ResNet-32 / CIFAR-100 | `R32_C100_FUSED_STATIC` | `R32_C100_G5_FUSED_B` | `R32_C100_G5_FUSED_P` |
| ResNet-110 / CIFAR-10 | `R110_C10_FUSED_STATIC` | `R110_C10_G10_FUSED_B` | `R110_C10_G10_FUSED_P` |
| ResNet-110 / CIFAR-100 | `R110_C100_FUSED_STATIC` | `R110_C100_G5_FUSED_B` | `R110_C100_G5_FUSED_P` |
| ResNet-101 / ImageNet | `R101_ImgNet_FUSED_STATIC` | `R101_ImgNet_G5_FUSED_B` | `R101_ImgNet_G5_FUSED_P` |

They come from the pretrained BlockDrop checkpoints (Wu et al., CVPR 2018), exported to ONNX, fused
(convolution + ReLU, convolution + residual Add + ReLU, Gemm + Sigmoid) and converted to PiSDF
without retraining. The static weights and the backbone weights of a network differ: the backbone is the
fine-tuned block-drop checkpoint.

## Record formats

* CIFAR-10: 1 label byte + 3072 pixel bytes (R, G, B planes of 32x32).
* CIFAR-100: 1 coarse label byte + 1 fine label byte + 3072 pixel bytes.
* ImageNet: int32 little-endian label + 3x224x224 pixel bytes (CHW, RGB), 150532 bytes per record.
