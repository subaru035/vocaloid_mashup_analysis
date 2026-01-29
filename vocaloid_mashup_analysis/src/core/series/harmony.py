# series/harmony.py
"""
Harmony series:
- 抽出: key_tonic, key_mode, key_conf, modulation_rate, prog_root_hist_0..11
- ペア: n_key_dist, delta_modrate, prog_dist
- 類似: harmony_sim
"""
import numpy as np
import librosa
import math

NAME = "harmony"

# Krumhansl-Kessler key profiles
_KK_MAJOR = np.array([6.35,2.23,3.48,2.33,4.38,4.09,2.52,5.19,2.39,3.66,2.29,2.88], float)
_KK_MINOR = np.array([6.33,2.68,3.52,5.38,2.60,3.53,2.54,4.75,3.98,2.69,3.34,3.17], float)

def _safe_norm(x):
    v = np.asarray(x, dtype=float)
    vmin = np.nanmin(v)
    vmax = np.nanmax(v)
    if not np.isfinite(vmin) or not np.isfinite(vmax) or vmax - vmin < 1e-12:
        return np.zeros_like(v, dtype=float)
    return (v - vmin) / (vmax - vmin)

def _estimate_key(chroma):
    # 各フレームで長短12キーのスコアを比較 → 最尤の (tonic, mode), conf を返す
    if chroma.size == 0:
        return 0, 1, 0.0
    v = chroma.mean(axis=1)  # 全体平均で代表キー（簡易）
    smaj = np.array([np.roll(_KK_MAJOR, k) @ v for k in range(12)], float)
    smin = np.array([np.roll(_KK_MINOR, k) @ v for k in range(12)], float)
    if smaj.max() >= smin.max():
        return int(np.argmax(smaj)), 1, float(smaj.max() / (smaj.sum() + 1e-8))
    else:
        return int(np.argmax(smin)), 0, float(smin.max() / (smin.sum() + 1e-8))

def _modulation_rate(chroma, sr, hop):
    # フレームごとキー系列 → 変化回数/分
    if chroma.size == 0: return 0.0
    series = []
    for i in range(chroma.shape[1]):
        v = chroma[:, i]
        smaj = [np.roll(_KK_MAJOR, k) @ v for k in range(12)]
        smin = [np.roll(_KK_MINOR, k) @ v for k in range(12)]
        mode = 1 if max(smaj) >= max(smin) else 0
        tonic = int(np.argmax(smaj) if mode == 1 else np.argmax(smin))
        series.append((tonic, mode))
    series = np.asarray(series, int)
    changes = np.sum(np.any(np.diff(series, axis=0) != 0, axis=1)) if len(series) > 1 else 0
    fps = sr / hop
    minutes = (chroma.shape[1] / fps) / 60.0
    return float(changes / max(minutes, 1e-6))

def _progression_root_hist(chroma):
    if chroma.size == 0:
        return np.ones(12, float) / 12.0
    roots = np.argmax(chroma, axis=0)
    hist = np.bincount(roots, minlength=12).astype(float)
    s = hist.sum()
    return hist / (s if s > 0 else 1.0)

def _key_distance(a_tonic, a_mode, b_tonic, b_mode):
    # 半音距離 + モード差分のペナルティ（簡易）
    semitone = min((a_tonic - b_tonic) % 12, (b_tonic - a_tonic) % 12)
    mode_pen = 3 if a_mode != b_mode else 0  # 長短違いのペナルティ
    return float(semitone + mode_pen)  # 0..15

def _js_distance(p, q):
    # Jensen–Shannon 距離（対数は自然対数）
    p = np.asarray(p, float); q = np.asarray(q, float)
    p = p / (p.sum() if p.sum() > 0 else 1.0)
    q = q / (q.sum() if q.sum() > 0 else 1.0)
    m = 0.5 * (p + q)
    def _kl(a, b):
        a = np.where(a <= 0, 1e-12, a); b = np.where(b <= 0, 1e-12, b)
        return float((a * np.log(a / b)).sum())
    return math.sqrt(0.5 * _kl(p, m) + 0.5 * _kl(q, m))

def extract(y, sr, ctx):
    hop = ctx.get("hop", 512)
    chroma = ctx.get("chroma")
    if chroma is None:
        chroma = librosa.feature.chroma_cqt(y=y, sr=sr, hop_length=hop)
    tonic, mode, conf = _estimate_key(chroma)
    modrate = _modulation_rate(chroma, sr, hop)
    hist = _progression_root_hist(chroma)
    out = {
        "key_tonic": int(tonic),
        "key_mode": int(mode),   # 1=major,0=minor
        "key_conf": float(conf),
        "modulation_rate": float(modrate),
    }
    out.update({f"prog_root_hist_{i}": float(hist[i]) for i in range(12)})
    return out

def pair_metrics(A, B, ctx):
    # key distance（0..15）→ 0..1 に正規化は add_series_similarity で
    kd = _key_distance(
        int(A.get("key_tonic", 0)), int(A.get("key_mode", 1)),
        int(B.get("key_tonic", 0)), int(B.get("key_mode", 1)),
    )
    # modulation diff
    dmod = abs(A.get("modulation_rate", np.nan) - B.get("modulation_rate", np.nan))
    # progression hist distance
    pa = np.array([A.get(f"prog_root_hist_{k}", 0.0) for k in range(12)], float)
    pb = np.array([B.get(f"prog_root_hist_{k}", 0.0) for k in range(12)], float)
    try:
        pdist = float(_js_distance(pa, pb))
    except Exception:
        pdist = np.nan
    return {"key_distance_eff": kd, "delta_modrate": dmod, "prog_dist": pdist}

def add_series_similarity(sim_df, ctx):
    # key_distance を 0..1 にスケール（最大15）
    if "key_distance_eff" in sim_df.columns:
        sim_df["n_key_dist"] = (sim_df["key_distance_eff"].astype(float) / 15.0).clip(0.0, 1.0)
    # ほかは min-max 正規化
    for col in ["delta_modrate", "prog_dist"]:
        if col in sim_df.columns:
            sim_df[f"n_{col}"] = _safe_norm(sim_df[col].values)
    # 類似
    sim_df["harmony_sim"] = 1.0 - (
        0.60 * sim_df.get("n_key_dist", 0.0) +
        0.25 * sim_df.get("n_prog_dist", 0.0) +
        0.15 * sim_df.get("n_delta_modrate", 0.0)
    )
    sim_df["harmony_sim"] = sim_df["harmony_sim"].clip(0.0, 1.0)
