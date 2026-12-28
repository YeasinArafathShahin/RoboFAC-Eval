!pip -q install -U transformers accelerate peft bitsandbytes qwen-vl-utils huggingface_hub decord scikit-learn matplotlib

import glob
import json
import os
import random
from pathlib import Path

import numpy as np
import torch

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {DEVICE} | VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB" if DEVICE == "cuda" else "CPU")