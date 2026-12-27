"""Populate the pinned model cache at setup time."""
import sys

from huggingface_hub import snapshot_download

from .adapters import CHECKPOINTS
from .hardware import preferred_model


if __name__ == "__main__":
    keys = {"gpt2", preferred_model(), *sys.argv[1:]}
    for key in sorted(keys):
        checkpoint = CHECKPOINTS[key]
        print(snapshot_download(checkpoint.model, revision=checkpoint.revision,
                                allow_patterns=["*.json", "*.txt", "*.safetensors"], max_workers=3))
