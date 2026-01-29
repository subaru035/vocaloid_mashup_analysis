# src/core/utils/base.py
import os
import yaml
import numpy as np
import librosa
from pathlib import Path
from datetime import datetime

# -------------------------
# Config
# -------------------------
DEFAULT_CONFIG = {
    "enabled_series": ["rhythm", "harmony", "timbre", "structure", "melody"],
    "weights": {
        "rhythm": 0.25,
        "harmony": 0.35,
        "timbre": 0.25,
        "structure": 0.10,
        "melody": 0.05,
        "loud": 0.00
    },
    "mode": {
        "sr": 16000,
        "hop": 1024,
        "max_duration_sec": 90,
        "use_fast_melody": True,
        "structure_step": 4,
        "structure_k": 6
    },
    "paths": {
        "mp3_dir": "data/mp3",
        "outdir": "outputs"
    },
    "parallel_workers": "auto"  # "auto" or int
}

def load_config(path="config.yaml"):
    p = Path(path)
    if not p.is_file():
        return DEFAULT_CONFIG.copy()
    with open(p, "r", encoding="utf-8") as f:
        user = yaml.safe_load(f) or {}
    # shallow-merge
    cfg = DEFAULT_CONFIG.copy()
    for k, v in user.items():
        if isinstance(v, dict) and k in cfg:
            cfg[k].update(v)
        else:
            cfg[k] = v
    return cfg

# -------------------------
# Logging
# -------------------------
def echo(*args):
    ts = datetime.now().strftime("%H:%M:%S")
    print(f"[{ts}]", *args)

# -------------------------
# Audio helpers
# -------------------------
def safe_load(path, sr=16000, mono=True, max_duration_sec=None):
    y, sr = librosa.load(path=path, sr=sr, mono=mono)
    if max_duration_sec and max_duration_sec > 0:
        y = y[: int(sr * max_duration_sec)]
    return y, sr

def compute_stft(y, hop=1024):
    import numpy as np
    S = np.abs(librosa.stft(y=y, n_fft=2048, hop_length=hop))
    return S

def onset_env(y, sr):
    return librosa.onset.onset_strength(y=y, sr=sr)

def chroma_cqt(y, sr, hop=1024):
    return librosa.feature.chroma_cqt(y=y, sr=sr, hop_length=hop)

# -------------------------
# Normalization helpers
# -------------------------
def minmax_norm(arr):
    v = np.asarray(arr, dtype=float)
    vmin = np.nanmin(v)
    vmax = np.nanmax(v)
    if not np.isfinite(vmin) or not np.isfinite(vmax) or vmax - vmin < 1e-12:
        return np.zeros_like(v, dtype=float)
    return (v - vmin) / (vmax - vmin)
