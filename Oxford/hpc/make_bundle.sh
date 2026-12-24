#!/bin/bash
# Run on the laptop (Git Bash). Packs committed Oxford code plus only the data the memory experiments need.
# WildChat (real users' chat text) is deliberately left out.
set -e
cd "$(dirname "$0")/../.."
OUT=${1:-mpcs_hpc.tar.gz}
{ git ls-files Oxford; ls Oxford/datasets/l*/raw/*.json Oxford/datasets/l*/processed/*.npz Oxford/datasets/longmemeval/processed/*.json \
  datasets/raw/NRC-VAD-Lexicon-v2.txt; } | sort -u | tar --force-local -czf "$OUT" -T -
ls -lh "$OUT"
