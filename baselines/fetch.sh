#!/usr/bin/env bash
# Fetches the competitor (baseline) code at the pinned commits used in the experiments.
# The competitor code is NOT vendored in this repository and is never modified;
# compatibility patches are applied in memory by scripts/_egit_*.py (see baselines/PATCHES.md).
set -euo pipefail
cd "$(dirname "$0")"
pin() { [ -d "$2" ] || git clone "$1" "$2"; git -C "$2" checkout --quiet "$3"; echo "$2 @ $(git -C "$2" rev-parse HEAD)"; }
pin https://github.com/DocF/multispectral-object-detection cft         fb591c9b163177c0e950db08e213e24ddc912d41  # CFT, AGPL-3.0
pin https://github.com/wandahangFY/YOLOv11-RGBT          yolov11rgbt  9cc2e208a3d3e8452e15b5ef47e1c536766aa1f7  # dual-stream YOLOv8n, AGPL-3.0
pin https://github.com/gjj45/DAMSDet                     damsdet      faeed361a0ff668550339fcf48a3b4eeeb128eb8  # DAMSDet, Apache-2.0
echo "Weights: see baselines/SETUP.md (yolov5l.pt sha256 3edc11d9...ddbf) and baselines/damsdet/SETUP.md."
