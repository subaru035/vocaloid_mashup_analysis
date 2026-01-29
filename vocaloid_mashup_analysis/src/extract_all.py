# src/extract_all.py
# -*- coding: utf-8 -*-
"""
Extract features from MP3 files into a single CSV (features_all.csv).

- 1曲=1行、系列プレフィックス付きの列名で出力（OrangeでON/OFFしやすい）
- Windows対応の並列処理（ProcessPoolExecutor）
- Resumeモード（既にCSVにあるtrackはスキップ）
- “重い特徴量”は --fast / --no-structure で抑制可能

Usage (example):
  python src/extract_all.py --mp3-dir data/mp3 --out-csv outputs/features_all.csv --n-jobs 6 --resume
"""

from __future__ import annotations

import argparse
import os
import sys
import math
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple

import numpy as np
import pandas as pd

try:
    from tqdm import tqdm
except Exception:
    tqdm = None  # fallback: no progress bar

import librosa


# ---------------------------
# Utility
# ---------------------------

A4 = 440.0
NOTE_NAMES_SHARP = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def safe_float(x: Any) -> Optional[float]:
    try:
        if x is None:
            return None
        v = float(x)
        if np.isnan(v) or np.isinf(v):
            return None
        return v
    except Exception:
        return None


def list_audio_files(mp3_dir: Path) -> List[Path]:
    exts = {".mp3", ".wav", ".flac", ".m4a", ".ogg"}
    files: List[Path] = []
    for p in mp3_dir.rglob("*"):
        if p.is_file() and p.suffix.lower() in exts:
            files.append(p)
    files.sort()
    return files


def read_done_tracks(csv_path: Path) -> set:
    if not csv_path.exists():
        return set()
    try:
        df = pd.read_csv(csv_path, encoding="utf-8")
        if "track" in df.columns:
            return set(df["track"].astype(str).tolist())
    except Exception:
        pass
    return set()


def ensure_parent_dir(out_csv: Path) -> None:
    out_csv.parent.mkdir(parents=True, exist_ok=True)


# ---------------------------
# Feature helpers
# ---------------------------

def load_audio_mono(path: Path, sr: int) -> Tuple[np.ndarray, int]:
    y, sr2 = librosa.load(str(path), sr=sr, mono=True)
    # avoid extremely short files
    if y is None or len(y) < sr2 * 2:
        raise ValueError("audio too short or failed to load")
    return y, sr2


def estimate_bpm(y: np.ndarray, sr: int) -> float:
    onset_env = librosa.onset.onset_strength(y=y, sr=sr)

    # librosa 0.10+ : librosa.feature.rhythm.tempo
    # librosa <0.10 : librosa.beat.tempo
    if hasattr(librosa, "feature") and hasattr(librosa.feature, "rhythm") and hasattr(librosa.feature.rhythm, "tempo"):
        tempo = librosa.feature.rhythm.tempo(onset_envelope=onset_env, sr=sr, aggregate=np.median)
    else:
        tempo = librosa.beat.tempo(onset_envelope=onset_env, sr=sr, aggregate=np.median)

    return float(tempo[0]) if np.ndim(tempo) else float(tempo)


def onset_stats(y: np.ndarray, sr: int) -> Dict[str, float]:
    onset_env = librosa.onset.onset_strength(y=y, sr=sr)
    return {
        "rhythm_onset_mean": float(np.mean(onset_env)),
        "rhythm_onset_std": float(np.std(onset_env)),
        "rhythm_onset_max": float(np.max(onset_env)),
    }


def beat_periodicity(y: np.ndarray, sr: int) -> float:
    """
    Rough periodicity score: autocorrelation peak of onset envelope (excluding lag=0).
    Higher => more periodic.
    """
    onset_env = librosa.onset.onset_strength(y=y, sr=sr)
    if len(onset_env) < 16:
        return 0.0
    ac = librosa.autocorrelate(onset_env, max_size=min(512, len(onset_env)-1))
    if len(ac) <= 1:
        return 0.0
    ac0 = ac[0] + 1e-9
    peak = float(np.max(ac[1:]) / ac0)
    return peak


def spectral_stats(y: np.ndarray, sr: int) -> Dict[str, float]:
    S = np.abs(librosa.stft(y))
    centroid = librosa.feature.spectral_centroid(S=S, sr=sr)
    bandwidth = librosa.feature.spectral_bandwidth(S=S, sr=sr)
    rolloff = librosa.feature.spectral_rolloff(S=S, sr=sr, roll_percent=0.85)
    flatness = librosa.feature.spectral_flatness(S=S)
    return {
        "timbre_spec_centroid_mean": float(np.mean(centroid)),
        "timbre_spec_bandwidth_mean": float(np.mean(bandwidth)),
        "timbre_spec_rolloff_mean": float(np.mean(rolloff)),
        "timbre_spec_flatness_mean": float(np.mean(flatness)),
    }


def mfcc_stats(y: np.ndarray, sr: int, n_mfcc: int = 13) -> Dict[str, float]:
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
    mu = np.mean(mfcc, axis=1)
    sd = np.std(mfcc, axis=1)
    out: Dict[str, float] = {}
    for i in range(n_mfcc):
        out[f"timbre_mfcc{i+1:02d}_mean"] = float(mu[i])
        out[f"timbre_mfcc{i+1:02d}_std"] = float(sd[i])
    return out


def estimate_key_chroma(y: np.ndarray, sr: int) -> Dict[str, Any]:
    """
    Simple key detection using chroma + Krumhansl-Schmuckler style templates.
    Returns tonic, mode, confidence and the chroma mean vector (12 dims).
    """
    chroma = librosa.feature.chroma_cqt(y=y, sr=sr)
    v = np.mean(chroma, axis=1)
    v = v / (np.sum(v) + 1e-9)

    # Major/minor templates (Krumhansl)
    major = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
    minor = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
    major = major / major.sum()
    minor = minor / minor.sum()

    def corr(a: np.ndarray, b: np.ndarray) -> float:
        a0 = a - a.mean()
        b0 = b - b.mean()
        return float(np.dot(a0, b0) / (np.linalg.norm(a0) * np.linalg.norm(b0) + 1e-9))

    best_score = -999.0
    best_tonic = 0
    best_mode = "major"

    for t in range(12):
        maj_t = np.roll(major, t)
        min_t = np.roll(minor, t)
        smaj = corr(v, maj_t)
        smin = corr(v, min_t)
        if smaj > best_score:
            best_score = smaj
            best_tonic = t
            best_mode = "major"
        if smin > best_score:
            best_score = smin
            best_tonic = t
            best_mode = "minor"

    # Confidence heuristic: map correlation [-1..1] -> [0..1]
    conf = max(0.0, min(1.0, (best_score + 1.0) / 2.0))

    out: Dict[str, Any] = {
        "harmony_key_tonic": NOTE_NAMES_SHARP[best_tonic],
        "harmony_key_mode": best_mode,
        "harmony_key_conf": float(conf),
    }
    # store chroma mean as 12 numeric cols (useful for cosine similarity later)
    for i, name in enumerate(NOTE_NAMES_SHARP):
        out[f"harmony_chroma_{name}"] = float(v[i])
    return out


def loudness_stats(y: np.ndarray) -> Dict[str, float]:
    rms = librosa.feature.rms(y=y)[0]
    return {
        "loud_rms_mean": float(np.mean(rms)),
        "loud_rms_std": float(np.std(rms)),
        "loud_rms_max": float(np.max(rms)),
    }


def structure_light(y: np.ndarray, sr: int) -> Dict[str, float]:
    """
    Very lightweight structure proxy:
    - compute RMS envelope -> smooth -> novelty from absolute diff
    - peaks in novelty ~ section boundaries (rough)
    """
    hop_length = 512
    rms = librosa.feature.rms(y=y, hop_length=hop_length)[0]
    if len(rms) < 16:
        return {"structure_section_count": 1.0, "structure_repeat_ratio": 0.0,
                "structure_section_len_mean": float(len(y)/sr), "structure_section_len_std": 0.0}

    # smooth
    win = 9
    kernel = np.ones(win) / win
    sm = np.convolve(rms, kernel, mode="same")

    nov = np.abs(np.diff(sm))
    thr = np.mean(nov) + 2.0 * np.std(nov)
    peaks = np.where(nov > thr)[0]

    # merge nearby peaks
    merged = []
    last = -999
    min_gap = 20  # frames
    for p in peaks.tolist():
        if p - last >= min_gap:
            merged.append(p)
            last = p

    # boundaries include start & end
    boundaries = [0] + merged + [len(sm)-1]
    boundaries = sorted(set(boundaries))
    section_lengths = np.diff(np.array(boundaries)) * (hop_length / sr)
    if len(section_lengths) == 0:
        section_lengths = np.array([len(y)/sr])

    section_count = float(len(section_lengths))
    sec_mean = float(np.mean(section_lengths))
    sec_std = float(np.std(section_lengths))

    # repeat proxy: quantize section lengths & count duplicates
    q = np.round(section_lengths, 1)
    _, counts = np.unique(q, return_counts=True)
    repeat_ratio = float(np.sum(counts[counts >= 2]) / np.sum(counts)) if np.sum(counts) > 0 else 0.0

    return {
        "structure_section_count": section_count,
        "structure_section_len_mean": sec_mean,
        "structure_section_len_std": sec_std,
        "structure_repeat_ratio": repeat_ratio,
    }


# ---------------------------
# Main per-track extraction
# ---------------------------

def extract_one(path_str: str, sr: int, fast: bool, use_structure: bool) -> Dict[str, Any]:
    """
    Worker function for multiprocessing (must be top-level & picklable).
    """
    path = Path(path_str)
    track = path.name
    t0 = time.time()

    base: Dict[str, Any] = {
        "track": track,
        "path": str(path),
        "updated_at": now_iso(),
    }

    try:
        y, sr2 = load_audio_mono(path, sr=sr)

        # Rhythm
        bpm = estimate_bpm(y, sr2)
        base["rhythm_bpm"] = float(bpm)
        base["rhythm_bpm_log"] = float(math.log(max(bpm, 1e-6)))
        base["rhythm_beat_periodicity"] = float(beat_periodicity(y, sr2))
        base.update(onset_stats(y, sr2))

        # Harmony / Key + chroma vector
        base.update(estimate_key_chroma(y, sr2))

        # Timbre
        base.update(spectral_stats(y, sr2))
        if not fast:
            base.update(mfcc_stats(y, sr2, n_mfcc=13))
        else:
            # still keep MFCC columns absent in fast mode (optional).
            # Orange can ignore missing cols; keeping them absent is fine.
            pass

        # Loudness (support info)
        base.update(loudness_stats(y))

        # Structure (optional)
        if use_structure:
            base.update(structure_light(y, sr2))

        base["elapsed_sec"] = float(time.time() - t0)
        base["error"] = ""
        return base

    except Exception as e:
        base["elapsed_sec"] = float(time.time() - t0)
        base["error"] = f"{type(e).__name__}: {e}"
        return base


# ---------------------------
# CLI
# ---------------------------

def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Extract ALL features into one CSV (parallel).")
    ap.add_argument("--mp3-dir", type=str, default="data/mp3", help="Input audio directory")
    ap.add_argument("--out-csv", type=str, default="outputs/features_all.csv", help="Output CSV path")
    ap.add_argument("--sr", type=int, default=22050, help="Sample rate for librosa.load")
    ap.add_argument("--n-jobs", type=int, default=0, help="Parallel workers (0=auto)")
    ap.add_argument("--resume", action="store_true", help="Skip tracks already in out-csv")
    ap.add_argument("--fast", action="store_true", help="Skip heavier features (e.g., MFCC stats)")
    ap.add_argument("--no-structure", action="store_true", help="Disable structure feature extraction")
    return ap.parse_args()


def main() -> int:
    args = parse_args()

    mp3_dir = Path(args.mp3_dir).expanduser().resolve()
    out_csv = Path(args.out_csv).expanduser().resolve()
    ensure_parent_dir(out_csv)

    if not mp3_dir.is_dir():
        print(f"[ERROR] mp3_dir does not exist: {mp3_dir}")
        return 1

    files = list_audio_files(mp3_dir)
    if len(files) == 0:
        print(f"[ERROR] No audio files found in: {mp3_dir}")
        return 1

    done = set()
    if args.resume:
        done = read_done_tracks(out_csv)

    targets = [p for p in files if p.name not in done]
    print(f"[INFO] Total files: {len(files)} / To process: {len(targets)} (resume={args.resume})")
    if len(targets) == 0:
        print("[INFO] Nothing to do.")
        return 0

    # Decide workers
    if args.n_jobs and args.n_jobs > 0:
        n_jobs = args.n_jobs
    else:
        # auto
        cpu = os.cpu_count() or 4
        n_jobs = max(1, min(cpu, 8))  # cap to 8 by default (stable)
    use_structure = not args.no_structure

    # Parallel extraction
    from concurrent.futures import ProcessPoolExecutor, as_completed

    rows: List[Dict[str, Any]] = []
    pbar = tqdm(total=len(targets)) if tqdm is not None else None

    print(f"[INFO] Parallel workers: {n_jobs} / fast={args.fast} / structure={use_structure}")
    with ProcessPoolExecutor(max_workers=n_jobs) as ex:
        futures = [
            ex.submit(extract_one, str(p), args.sr, args.fast, use_structure)
            for p in targets
        ]
        for fut in as_completed(futures):
            res = fut.result()
            rows.append(res)
            if pbar is not None:
                pbar.update(1)

    if pbar is not None:
        pbar.close()

    # Append to existing CSV if resume, else write new
    df_new = pd.DataFrame(rows)

    if out_csv.exists():
        try:
            df_old = pd.read_csv(out_csv, encoding="utf-8")
            df = pd.concat([df_old, df_new], ignore_index=True)
        except Exception:
            df = df_new
    else:
        df = df_new

    # De-duplicate by track (keep latest)
    if "track" in df.columns and "updated_at" in df.columns:
        df = df.sort_values("updated_at").drop_duplicates(subset=["track"], keep="last")

    df.to_csv(out_csv, index=False, encoding="utf-8-sig")
    err_count = int((df_new.get("error", "") != "").sum()) if "error" in df_new.columns else 0
    print(f"[OK] Saved features -> {out_csv}")
    print(f"[INFO] This run: {len(df_new)} processed, errors={err_count}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
