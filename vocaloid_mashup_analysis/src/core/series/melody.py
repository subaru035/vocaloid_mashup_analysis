# series/melody.py
"""
Melody series (light):
- 抽出: melodic_range, melodic_var, melodic_density, melody_contour_code
- ペア: melody_contour_sim（コサイン類似）、（任意で delta_melodic_range/var も可）
- 類似: melody_sim = (contour_sim + 1) / 2
"""
import numpy as np
import librosa

NAME = "melody"

def _contour_code_from_midi(midi, target_len=128):
    m = np.asarray(midi, float)
    if np.sum(np.isfinite(m)) < 3:
        return ""
    # NaN を線形補完
    idx = np.flatnonzero(np.isfinite(m))
    m2 = np.interp(np.arange(len(m)), idx, m[idx])
    # 固定長に間引き
    ids = np.linspace(0, len(m2)-1, target_len).astype(int)
    seq = m2[ids]
    diff = np.diff(seq, prepend=seq[0])
    sign = np.sign(diff)
    mp = {-1.0: "m", 0.0: "e", 1.0: "p"}
    return "".join(mp.get(float(s), "e") for s in sign)

def _contour_vec(code):
    if not isinstance(code, str) or not code:
        return None
    mp = {"m": -1.0, "e": 0.0, "p": 1.0}
    v = np.array([mp.get(c, 0.0) for c in code[:128]], float)
    return v if v.size > 0 else None

def _cosine_sim(a, b):
    if a is None or b is None: return np.nan
    denom = (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12)
    return float((a @ b) / denom)

def extract(y, sr, ctx):
    hop = ctx.get("hop", 512)
    use_fast = ctx.get("use_fast_melody", True)
    fmin = librosa.note_to_hz("C2")
    fmax = librosa.note_to_hz("C7")
    try:
        if use_fast:
            f0 = librosa.yin(y=y, fmin=fmin, fmax=fmax, sr=sr,
                             frame_length=2048, hop_length=hop)
            f0[f0 <= 0] = np.nan
        else:
            f0, _, _ = librosa.pyin(y=y, fmin=fmin, fmax=fmax, sr=sr,
                                    frame_length=2048, hop_length=hop)
    except Exception:
        f0 = np.full(1, np.nan, float)

    midi = librosa.hz_to_midi(f0)
    midi_valid = midi[np.isfinite(midi)]
    if midi_valid.size == 0:
        return {"melodic_range": np.nan, "melodic_var": np.nan,
                "melodic_density": 0.0, "melody_contour_code": ""}

    melodic_range = float(np.nanmax(midi_valid) - np.nanmin(midi_valid))
    melodic_var   = float(np.nanstd(midi_valid))
    melodic_density = float(np.isfinite(midi).mean())
    contour_code = _contour_code_from_midi(midi)

    return {
        "melodic_range": melodic_range,
        "melodic_var": melodic_var,
        "melodic_density": melodic_density,
        "melody_contour_code": contour_code,
    }

def pair_metrics(A, B, ctx):
    ca = _contour_vec(A.get("melody_contour_code", ""))
    cb = _contour_vec(B.get("melody_contour_code", ""))
    contour_sim = _cosine_sim(ca, cb)
    # （必要なら下を有効化）
    # d_range = abs(A.get("melodic_range", np.nan) - B.get("melodic_range", np.nan))
    # d_var   = abs(A.get("melodic_var",   np.nan) - B.get("melodic_var",   np.nan))
    return {
        "melody_contour_sim": contour_sim,
        # "delta_melodic_range": d_range,
        # "delta_melodic_var": d_var,
    }

def add_series_similarity(sim_df, ctx):
    # [-1,1] → [0,1]
    if "melody_contour_sim" in sim_df.columns:
        sim = (sim_df["melody_contour_sim"].astype(float) + 1.0) / 2.0
        sim_df["melody_sim"] = sim.clip(0.0, 1.0)
    else:
        sim_df["melody_sim"] = np.nan
