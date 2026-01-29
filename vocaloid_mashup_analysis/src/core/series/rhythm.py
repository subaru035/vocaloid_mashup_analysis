# series/rhythm.py
"""
Rhythm series:
- 抽出: BPM, beat_corr, syncopation_idx, swing_ratio, tempo_curve_var
- ペア: delta_bpm, delta_beat, delta_syncop, delta_swing, delta_tempo_var
- 類似: rhythm_sim
"""
import numpy as np
import librosa
from librosa.feature import rhythm as lbrhythm

NAME = "rhythm"

def _safe_norm(x):
    # [min,max] → [0,1] の安全正規化（全同値は0）
    v = np.asarray(x, dtype=float)
    vmin = np.nanmin(v)
    vmax = np.nanmax(v)
    if not np.isfinite(vmin) or not np.isfinite(vmax) or vmax - vmin < 1e-12:
        return np.zeros_like(v, dtype=float)
    return (v - vmin) / (vmax - vmin)

def extract(y, sr, ctx):
    hop = ctx.get("hop", 512)
    # onset envelope は ctx にあれば再利用
    onset_env = ctx.get("onset_env")
    if onset_env is None:
        onset_env = librosa.onset.onset_strength(y=y, sr=sr)
    # BPM（推定テンポの代表値）
    tempo_est = float(lbrhythm.tempo(onset_envelope=onset_env, sr=sr, aggregate=np.median))
    # 拍検出
    _, beats = librosa.beat.beat_track(onset_envelope=onset_env, sr=sr, units="frames")
    # 拍周期性の粗い指標：onsetの自己相関分散
    beat_corr = float(np.nanvar(onset_env)) if onset_env.size else np.nan

    # シンコペーション（弱拍＞強拍 の度合い）
    if len(beats) >= 4:
        strong = onset_env[beats[::2]]
        weak   = onset_env[beats[1::2]]
        syncopation = float((weak.mean() - strong.mean()) / (weak.mean() + strong.mean() + 1e-8))
        # スウィング比：各拍を2分割して前半/後半比
        halves = []
        for b0, b1 in zip(beats[:-1], beats[1:]):
            mid = (b0 + b1) // 2
            if mid > b0 and b1 > mid:
                halves.append((onset_env[b0:mid].mean(), onset_env[mid:b1].mean()))
        if halves:
            a = np.array(halves, float)
            swing_ratio = float(np.nanmean((a[:, 0] + 1e-8) / (a[:, 1] + 1e-8)))
        else:
            swing_ratio = np.nan
    else:
        syncopation = np.nan
        swing_ratio = np.nan

    # テンポ揺れ：tempogram の分散
    tg = librosa.feature.tempogram(onset_envelope=onset_env, sr=sr)
    tempo_curve_var = float(np.nanvar(tg)) if tg.size else np.nan

    return {
        "bpm": tempo_est,
        "beat_corr": beat_corr,
        "syncopation_idx": syncopation,
        "swing_ratio": swing_ratio,
        "tempo_curve_var": tempo_curve_var,
    }

def pair_metrics(A, B, ctx):
    # 差分（絶対値）
    delta_bpm   = abs(A.get("bpm", np.nan) - B.get("bpm", np.nan))
    delta_beat  = abs(A.get("beat_corr", np.nan) - B.get("beat_corr", np.nan))
    delta_sync  = abs(A.get("syncopation_idx", np.nan) - B.get("syncopation_idx", np.nan))
    delta_swing = abs(A.get("swing_ratio", np.nan) - B.get("swing_ratio", np.nan))
    delta_tvar  = abs(A.get("tempo_curve_var", np.nan) - B.get("tempo_curve_var", np.nan))

    return {
        "delta_bpm": delta_bpm,
        "delta_beat": delta_beat,
        "delta_syncop": delta_sync,
        "delta_swing": delta_swing,
        "delta_tempo_var": delta_tvar,
    }

def add_series_similarity(sim_df, ctx):
    # 正規化列を作成
    for col in ["delta_bpm", "delta_beat", "delta_syncop", "delta_swing", "delta_tempo_var"]:
        if col in sim_df.columns:
            sim_df[f"n_{col}"] = _safe_norm(sim_df[col].values)
    # 類似度（重みは控えめ）
    w = ctx.get("weights", {}).get(NAME, None)  # total合成用の重みは pipeline 側で使用
    # シリーズ内の合成は固定式（必要なら config に出してもOK）
    sim_df["rhythm_sim"] = 1.0 - (
        0.30 * sim_df.get("n_delta_bpm", 0.0) +
        0.20 * sim_df.get("n_delta_beat", 0.0) +
        0.25 * sim_df.get("n_delta_syncop", 0.0) +
        0.15 * sim_df.get("n_delta_swing", 0.0) +
        0.10 * sim_df.get("n_delta_tempo_var", 0.0)
    )
    # 範囲クリップ
    sim_df["rhythm_sim"] = sim_df["rhythm_sim"].clip(lower=0.0, upper=1.0)
