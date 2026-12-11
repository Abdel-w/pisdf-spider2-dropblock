# Kernel shape manifests

Lists of the operator shapes (convolutions, pooling, Gemm, fused variants) that the TVM
kernel library has to contain, one manifest per kernel-library family:

| file | family | networks |
|---|---|---|
| `cifar_union_tvm_shapes.json` | `cifar` | ResNet-32 and ResNet-110 on CIFAR-10/100 (static and dynamic) |
| `r101_imagenet_union_tvm_shapes.json` | `r101_imagenet` | ResNet-101 on ImageNet (static and dynamic) |

They were written by the ONNX-to-PiSDF converter (one `<model>_tvm_shapes.json` per model) and merged
with `../make_union_shapes.py`. Convolution shapes are listed ungrained: `gen_tvm_kernels.py --grains`
adds the channel-grain variants used when `TargetParallelism` G is greater than 1.
`R101_ImgNet_G5_P_v2_tvm_shapes.json` is the manifest of the ResNet-101 policy network alone.
