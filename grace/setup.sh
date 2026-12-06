#!/bin/bash
# One-time setup on a Grace login node (has internet): download model + CORD, build caches.
set -e
source "$SCRATCH/rde_project/grace/env.sh"
$PY - <<'PY'
import torch, transformers
print("torch", torch.__version__, "transformers", transformers.__version__)
from transformers import AutoModel, AutoProcessor
AutoProcessor.from_pretrained("microsoft/layoutlmv3-base", apply_ocr=False)
AutoModel.from_pretrained("microsoft/layoutlmv3-base")
from rde.encoding import Encoder
from rde.data import ReceiptStore, track_b_suites, track_a_suites
enc = Encoder()
for split in ("train", "val", "test"):
    st = ReceiptStore(split, enc)              # writes data/cache/pixels_<split>.pt
    if split != "train":
        track_b_suites(split, st, enc)         # writes data/cache/pixels_trackB_<split>_<level>.pt
        print(split, {k: len(v) for k, v in track_a_suites(split, st).items()})
    print(split, len(st.refs), "receipts cached")
PY
echo SETUP_OK
