#!/usr/bin/env bash
# get_weights.sh - download the model weights into Code/dat/fused/ and verify them.
#
# usage: get_weights.sh [URL]
#   URL  address of dropblock_fused_weights.tar.gz   [$WEIGHTS_URL, else the GitHub release of this repository]
set -euo pipefail

DEFAULT_URL="https://github.com/Abdel-w/pisdf-spider2-dropblock/releases/download/1.0/dropblock_fused_weights.tar.gz"
URL="${1:-${WEIGHTS_URL:-$DEFAULT_URL}}"

DEST="$(cd "$(dirname "${BASH_SOURCE[0]}")/../dat/fused" && pwd)"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

curl -fL --retry 3 -o "$TMP/weights.tar.gz" "$URL"
tar -xzf "$TMP/weights.tar.gz" -C "$DEST" --wildcards '*_weights.bin'
(cd "$DEST" && sha256sum -c SHA256SUMS)
echo "weights written to $DEST"
