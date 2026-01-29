# series/structure.py
"""
Structure series:
- 抽出: section_count, section_len_mean, section_len_var, section_seq(JSON)
- ペア: dtw_sec（セクション長列のDTW距離）
- 類似: structure_sim = 1 - n_dtw_sec
"""
import numpy as np
import librosa
import json

NAME = "structure"

def _safe_norm(x):
    v = np.asarray(x, dtype=float)
    vmin = np.nanmin(v)
    vmax = np.nanmax(v)
    if not np.isfinite(vmin) or not np.isfinite(vmax) or vmax - vmin < 1e-12:
        return np.zeros_like(v, dtype=float)
    return (v - vmin) / (vmax - vmin)

def _dtw_1d(a, b):
    if len(a) == 0 or len(b) == 0:
        return np.nan
    n, m = len(a), len(b)
    D = np.full((n + 1, m + 1), np.inf); D[0, 0] = 0.0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = abs(a[i - 1] - b[j - 1])
            D[i, j] = cost + min(D[i - 1, j], D[i, j - 1], D[i - 1, j - 1])
    return float(D[n, m] / (n + m))

def extract(y, sr, ctx):
    hop = ctx.get("hop", 512)
    chroma = ctx.get("chroma")
    if chroma is None:
        chroma = librosa.feature.chroma_cqt(y=y, sr=sr, hop_length=hop)
    # 速さ優先の粗化（configで step を渡してもOK）
    step = int(ctx.get("structure_step", 4))
    if step > 1:
        chroma = chroma[:, ::step] if chroma.shape[1] // step >= 2 else chroma

    # 自己類似行列 → 近傍抑制 → agglomerativeでおおまかな境界
    R = librosa.segment.recurrence_matrix(chroma, mode="affinity", sym=True)
    R = librosa.segment.timelag_filter(R, width=9)
    D = 1.0 - R
    k = int(ctx.get("structure_k", 6))
    try:
        bounds_idx = librosa.segment.agglomerative(D, k)  # k を第2引数（位置引数）で
    except Exception:
        bounds_idx = np.array([0], int)

    # 境界→セクション長列
    T = chroma.shape[1]
    bounds = np.sort(np.unique(np.concatenate([[0], bounds_idx, [T]])))
    sections = np.diff(bounds)
    if sections.size == 0:
        return {"section_count": 1, "section_len_mean": np.nan,
                "section_len_var": np.nan, "section_seq": json.dumps([])}
    return {
        "section_count": int(len(sections)),
        "section_len_mean": float(np.mean(sections)),
        "section_len_var": float(np.var(sections)),
        "section_seq": json.dumps([int(v) for v in sections]),
    }

def pair_metrics(A, B, ctx):
    def loads(x):
        try:
            return np.array(json.loads(x), float)
        except Exception:
            return np.array([], float)
    sa = loads(A.get("section_seq", "[]"))
    sb = loads(B.get("section_seq", "[]"))
    dist = _dtw_1d(sa, sb)
    return {"dtw_sec": dist}

def add_series_similarity(sim_df, ctx):
    if "dtw_sec" in sim_df.columns:
        sim_df["n_dtw_sec"] = _safe_norm(sim_df["dtw_sec"].values)
        sim_df["structure_sim"] = (1.0 - sim_df["n_dtw_sec"]).clip(0.0, 1.0)
    else:
        sim_df["structure_sim"] = np.nan
