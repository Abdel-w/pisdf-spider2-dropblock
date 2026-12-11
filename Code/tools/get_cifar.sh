#!/usr/bin/env bash
# get_cifar.sh - download the CIFAR-10 and CIFAR-100 test sets (binary version) into Code/dat/:
#   test_batch.bin  (CIFAR-10, 10000 records of 1 label byte + 3072 pixel bytes)
#   test.bin        (CIFAR-100, 10000 records of 2 label bytes + 3072 pixel bytes)
# Source: https://www.cs.toronto.edu/~kriz/cifar.html
set -euo pipefail
DAT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../dat" && pwd)"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

curl -fL -o "$TMP/c10.tar.gz"  https://www.cs.toronto.edu/~kriz/cifar-10-binary.tar.gz
curl -fL -o "$TMP/c100.tar.gz" https://www.cs.toronto.edu/~kriz/cifar-100-binary.tar.gz
tar -xzf "$TMP/c10.tar.gz"  -C "$TMP" cifar-10-batches-bin/test_batch.bin
tar -xzf "$TMP/c100.tar.gz" -C "$TMP" cifar-100-binary/test.bin
mv "$TMP/cifar-10-batches-bin/test_batch.bin" "$DAT/test_batch.bin"
mv "$TMP/cifar-100-binary/test.bin"           "$DAT/test.bin"

[[ $(stat -c %s "$DAT/test_batch.bin") -eq 30730000 ]] || { echo "test_batch.bin has an unexpected size" >&2; exit 1; }
[[ $(stat -c %s "$DAT/test.bin")       -eq 30740000 ]] || { echo "test.bin has an unexpected size" >&2; exit 1; }
echo "CIFAR test sets written to $DAT"
