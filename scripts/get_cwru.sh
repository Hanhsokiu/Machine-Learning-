#!/usr/bin/env bash
# Tai bo du lieu CWRU (ban .npz, ~630 MB) tu GitHub vao data/external/
set -euo pipefail
mkdir -p data/external
if [ ! -d data/external/CWRU_Bearing_NumPy ]; then
  git clone --depth 1 https://github.com/srigas/CWRU_Bearing_NumPy.git data/external/CWRU_Bearing_NumPy
fi
echo "So file .npz: $(find data/external/CWRU_Bearing_NumPy/Data -name '*.npz' | wc -l) (mong doi 161)"
