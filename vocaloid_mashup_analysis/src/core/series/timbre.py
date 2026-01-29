# series/timbre.py
"""
Timbre series:
- 抽出: spec_centroid_mean, spec_bandwidth_mean, MFCC mean/var(1..13),
        spectral_flux_mean, spectral_flatness_mean, spectral_rolloff_mean
- ペア: delta_centroid, delta_bandwidth, mfcc_dist, delta_flux, delta_flat, delta_roll
- 類似: timbre_sim
"""
import numpy as np
import librosa

NAME = "timbre"

def _safe_norm(x):
    v = np.asarray(x, dtype=float)
    vmin = np.nanmin(v)
    vmax = np.nanmax(v)
    if not np.isfinite(vmin) or not np.isfinite(vmax) or vmax - vmin < 1e-12:
        return np.zeros_like(v, dtype=float)
    return (v - vmin) / (vmax - vmin)

def _cosine_dist(a, b):
    if a is None or b is None: return np.nan
    a = np.asarray(a, float); b = np.asarray(b, float)
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))): return np.nan
    denom = (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12)
    return float(1.0 - (a @ b) / denom)

def extract(y, sr, ctx):
    hop = ctx.get("hop", 512)
    S_mag = ctx.get("S")
    if S_mag is None:
        S_mag = np.abs(librosa.stft(y=y, n_fft=2048, hop_length=hop))
    # スペクトル系
    centroid = librosa.feature.spectral_centroid(S=S_mag).mean()
    bandwidth = librosa.feature.spectral_bandwidth(S=S_mag).mean()
    flatness = librosa.feature.spectral_flatness(S=S_mag).mean()
    rolloff = librosa.feature.spectral_rolloff(sr=sr, S=S_mag).mean()
    # MFCC
    power_db = librosa.power_to_db((S_mag**2))
    mfcc = librosa.feature.mfcc(S=power_db, sr=sr, n_mfcc=13)
    mfcc_mean = mfcc.mean(axis=1)
    mfcc_var  = mfcc.var(axis=1)
    # onset-based flux
    flux = librosa.onset.onset_strength(S=S_mag, sr=sr).mean()

    out = {
        "spec_centroid_mean": float(centroid),
        "spec_bandwidth_mean": float(bandwidth),
        "spectral_flatness_mean": float(flatness),
        "spectral_rolloff_mean": float(rolloff),
        "spectral_flux_mean": float(flux),
    }
    out.update({f"mfcc_mean_{i+1}": float(mfcc_mean[i]) for i in range(13)})
    out.update({f"mfcc_var_{i+1}": float(mfcc_var[i]) for i in range(13)})
    return out

def pair_metrics(A, B, ctx):
    d_cent = abs(A.get("spec_centroid_mean", np.nan) - B.get("spec_centroid_mean", np.nan))
    d_bw   = abs(A.get("spec_bandwidth_mean", np.nan) - B.get("spec_bandwidth_mean", np.nan))
    d_flux = abs(A.get("spectral_flux_mean", np.nan) - B.get("spectral_flux_mean", np.nan))
    d_flat = abs(A.get("spectral_flatness_mean", np.nan) - B.get("spectral_flatness_mean", np.nan))
    d_roll = abs(A.get("spectral_rolloff_mean", np.nan) - B.get("spectral_rolloff_mean", np.nan))
    # MFCC コサイン距離
    ma = np.array([A.get(f"mfcc_mean_{i+1}", np.nan) for i in range(13)], float)
    mb = np.array([B.get(f"mfcc_mean_{i+1}", np.nan) for i in range(13)], float)
    mfcc_dist = _cosine_dist(ma, mb)

    return {
        "delta_centroid": d_cent,
        "delta_bandwidth": d_bw,
        "mfcc_dist": mfcc_dist,
        "delta_flux": d_flux,
        "delta_flat": d_flat,
        "delta_roll": d_roll,
    }

def add_series_similarity(sim_df, ctx):
    for col in ["delta_centroid", "delta_bandwidth", "mfcc_dist", "delta_flux", "delta_flat", "delta_roll"]:
        if col in sim_df.columns:
            sim_df[f"n_{col}"] = _safe_norm(sim_df[col].values)
    sim_df["timbre_sim"] = 1.0 - (
        0.35 * sim_df.get("n_delta_centroid", 0.0) +
        0.20 * sim_df.get("n_delta_bandwidth", 0.0) +
        0.25 * sim_df.get("n_mfcc_dist", 0.0) +
        0.10 * sim_df.get("n_delta_flux", 0.0) +
        0.10 * sim_df.get("n_delta_flat", 0.0)
    )
    sim_df["timbre_sim"] = sim_df["timbre_sim"].clip(0.0, 1.0)
