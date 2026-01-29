import pandas as pd
import numpy as np
from itertools import combinations
import math
import re
from pathlib import Path

def normalize_title(filename: str) -> str:
    """
    ファイル名から“曲名っぽい部分”を作る（完全一致ではなく、同名除外用のゆるい正規化）
    """
    s = Path(filename).stem  # 拡張子除去

    # ありがちな末尾タイムスタンプ（例: _202510071701 など）を削る
    s = re.sub(r"[_\-]\d{8,14}$", "", s)

    # instタグ周りを削る（inst_ / _inst / (inst) / ／inst 等を想定）
    s = re.sub(r"(?i)\binst\b", "", s)
    s = s.replace("inst_", "").replace("_inst", "")
    s = re.sub(r"(?i)inst[)\]】）]*", "", s)

    # 括弧書き注釈を削る（雑に）
    s = re.sub(r"[\(\（\[\【].*?[\)\）\]\】]", "", s)

    # 余計な記号をスペースに
    s = re.sub(r"[＿_／/・\-]+", " ", s)

    # 連続スペースを詰めて小文字化（日本語はそのまま）
    s = re.sub(r"\s+", " ", s).strip().lower()

    return s



def bpm_diffs(bpm_a: float, bpm_b: float):
    a = float(bpm_a); b = float(bpm_b)
    lo = min(a, b); hi = max(a, b)
    ratio = hi / (lo + 1e-9)
    logdiff = abs(math.log((a + 1e-9) / (b + 1e-9)))
    pct = (ratio - 1.0) * 100.0
    return ratio, logdiff, pct

def key_distance_0_6(k1: int, k2: int) -> int:
    d = abs(int(k1) - int(k2)) % 12
    return int(min(d, 12 - d))  # 0..6

def key_ok_class(dist: int) -> str:
    if dist == 0:
        return "SAME"
    # ±5（完全四度/五度）は距離としては 5
    if dist == 5:
        return "FIFTH"
    return "OTHER"



def get_key_compatibility(k1, k2):
    """Keyの相性を0.0~1.0で返す (±2半音までを許容)"""
    diff = abs(k1 - k2) % 12
    if diff == 0: return 1.0        # 同一
    if diff in [5, 7]: return 0.9   # 五度圏の隣
    if diff in [2, 10]: return 0.7  # ±2半音 (要調整)
    if diff in [1, 11]: return 0.5  # ±1半音 (要調整)
    return 0.0

def calculate_cosine_sim(v1, v2):
    """コサイン類似度の計算"""
    return np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))

# 1. データの読み込み
from pathlib import Path
data_csv = Path(r"vocaloid_mashup_analysis\outputs\features_all.csv")
df = pd.read_csv(data_csv)
all_pairs = []

# 2. 総当たり計算 (nC2)
# 全ての曲の組み合わせをチェック
for i, j in combinations(range(len(df)), 2):
    row1 = df.iloc[i]
    row2 = df.iloc[j]
    
    # --- A. BPM足切り (±10%以内) ---
    # どちらをベースにしても良いが、ここではrow1を基準とする
    bpm_ratio = row2['bpm'] / row1['bpm']
    if not (0.85 <= bpm_ratio <= 1.15): continue # 余裕を持って±15%
    
    # --- B. Key相性判定 ---
    k_score = get_key_compatibility(row1['key_idx'], row2['key_idx'])
    if k_score == 0: continue
    
    # --- C. 各軸の類似度計算 ---
    # Timbreベクトル
    v1_t = [row1['t_cent_mean'], row1['t_band_mean'], row1['t_mfcc_1'], row1['t_mfcc_2']]
    v2_t = [row2['t_cent_mean'], row2['t_band_mean'], row2['t_mfcc_1'], row2['t_mfcc_2']]
    t_sim = calculate_cosine_sim(v1_t, v2_t)
    
    # Rhythmベクトル
    v1_r = [row1['r_onset_std'], row1['r_tempo_1'], row1['r_tempo_2'], row1['r_tempo_3']]
    v2_r = [row2['r_onset_std'], row2['r_tempo_1'], row2['r_tempo_2'], row2['r_tempo_3']]
    r_sim = calculate_cosine_sim(v1_r, v2_r)
    
    # --- D. 総合スコア (max思想) ---
    # どれかの軸が優れていれば良い
    match_score = max(t_sim, r_sim) * k_score * 100
    
    # 結果の格納
    all_pairs.append({
        'Track_A': row1['filename'],
        'Track_B': row2['filename'],
        'Total_Match_Score': round(match_score, 2),
        'Key_Compatibility': k_score,
        'BPM_Ratio': round(bpm_ratio, 3),
        'Timbre_Sim': round(t_sim, 3),
        'Rhythm_Sim': round(r_sim, 3),
        'Structure_Sim': round(row1['s_repeat_density'] / row2['s_repeat_density'] if row2['s_repeat_density'] != 0 else 0, 3) # 簡易比較
    })
# features_df は features_all.csv を読んだDataFrame想定
# 例: columns に ["track","rhythm_bpm","harmony_key_tonic","harmony_key_mode","...","key_idx"] がある

features_df["title_norm"] = features_df["track"].apply(normalize_title)

rows = []
n = len(features_df)

for i in range(n):
    A = features_df.iloc[i]
    for j in range(i+1, n):
        B = features_df.iloc[j]

        # --- 同名曲除外（ここが追加） ---
        if A["title_norm"] == B["title_norm"]:
            continue

        # --- BPM差（ここが追加） ---
        bpm_ratio, bpm_logdiff, bpm_pct = bpm_diffs(A["rhythm_bpm"], B["rhythm_bpm"])

        # --- Key差（ここが追加） ---
        kd = key_distance_0_6(A["key_idx"], B["key_idx"])
        kclass = key_ok_class(kd)

        # ここで足切りするなら（例）
        # if bpm_logdiff > BPM_LOGDIFF_TH: continue
        # if kclass == "OTHER": continue  # など

        row = {
            "track_a": A["track"],
            "track_b": B["track"],
            "title_a": A["title_norm"],
            "title_b": B["title_norm"],

            # 追加：BPM差・Key差
            "bpm_a": float(A["rhythm_bpm"]),
            "bpm_b": float(B["rhythm_bpm"]),
            "bpm_ratio": float(bpm_ratio),
            "bpm_logdiff": float(bpm_logdiff),
            "bpm_pct": float(bpm_pct),

            "key_idx_a": int(A["key_idx"]),
            "key_idx_b": int(B["key_idx"]),
            "key_distance": int(kd),
            "key_class": kclass,

            # ↓ ここから下はあなたの既存の類似度計算を入れる
            # "timbre_sim": ...
            # "rhythm_sim": ...
            # "structure_sim": ...
            # "total_sim": ...
        }
        rows.append(row)





# 3. CSV出力
result_df = pd.DataFrame(all_pairs)
# スコアの高い順にソート
result_df = result_df.sort_values('Total_Match_Score', ascending=False)
result_df.to_csv("matching_results.csv", index=False, encoding='utf-8-sig')

print(f"全 {len(result_df)} 通りの有望な組み合わせを matching_results.csv に保存しました。")