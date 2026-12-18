"""Download the pinned Timestral weights (5M, 28M, 123M, 209M; ~1.4 GB) into models/hf.

The benchmark itself always loads them offline (HF_HUB_OFFLINE=1), so run this once after
`uv sync`.  Usage: python scripts/download_models.py [5M 28M ...]
"""
import os
import sys

os.environ["HF_HUB_OFFLINE"] = "0"
from tsbench.models import MODEL_REVISIONS  # noqa: E402  (sets HF_HOME=models/hf)
from huggingface_hub import snapshot_download  # noqa: E402

for size in sys.argv[1:] or list(MODEL_REVISIONS):
    path = snapshot_download(f"mistralai/Timestral-{size}", revision=MODEL_REVISIONS[size])
    print(f"Timestral-{size} @ {MODEL_REVISIONS[size][:10]} -> {path}")
