import os

from huggingface_hub import snapshot_download

snapshot_download(
    repo_id=os.environ["MODEL_ID"],
    local_dir=os.environ["MODEL_DIR"],
    token=os.getenv("HF_TOKEN") or None,
    ignore_patterns=["*.pt", "original/*"],
)
