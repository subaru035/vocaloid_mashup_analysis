# src/core/analyze_series.py
"""
解析フェーズ：features.csv を読み
- すべての曲ペアを生成
- 各 series の pair_metrics() で差分/距離列を拡張
- 各 series の add_series_similarity() で *_sim 列を生成
- weights で total_sim を作成
- 結果CSVを出力
"""
import os
import pandas as pd
import numpy as np
from pathlib import Path
from itertools import combinations

from core.utils.base import load_config, echo, minmax_norm
from core.series import load_series_modules

def run_analyze(features_csv, outdir, config=None):
    cfg = config or load_config()
    features_csv = Path(features_csv).expanduser().resolve()
    outdir = Path(outdir).expanduser().resolve()
    outdir.mkdir(parents=True, exist_ok=True)

    if not features_csv.is_file():
        echo(f"ERROR: features.csv not found → {features_csv}")
        return None

    df = pd.read_csv(features_csv)
    if len(df) < 2:
        echo("ERROR: need >= 2 tracks")
        return None

    echo(f"ANALYZE start: {len(df)} tracks")
    mods = load_series_modules(cfg.get("enabled_series", []))

    # 1) 全ペア生成
    pairs = []
    for i, j in combinations(range(len(df)), 2):
        A = df.iloc[i].to_dict()
        B = df.iloc[j].to_dict()
        row = {"track_A": A.get("track", f"idx_{i}"),
               "track_B": B.get("track", f"idx_{j}")}
        # seriesごとの差分/距離
        for mod in mods:
            try:
                row.update(mod.pair_metrics(A, B, ctx=cfg))
            except Exception as e:
                row[f"{mod.NAME}_error"] = str(e)
        pairs.append(row)

    sim = pd.DataFrame(pairs)

    # 2) seriesごとの類似列を追加（内部で必要な正規化も実施）
    for mod in mods:
        try:
            mod.add_series_similarity(sim, ctx=cfg)
        except Exception as e:
            echo(f"WARN: {mod.NAME}.add_series_similarity failed: {e}")

    # 3) total_sim を合成（存在する列だけ）
    weights = cfg.get("weights", {})
    sim["total_sim"] = 0.0
    for name, w in weights.items():
        col = f"{name}_sim"
        if col in sim.columns and w:
            sim["total_sim"] += float(w) * sim[col].astype(float)

    # 4) 保存
    pair_csv = outdir / "pair_similarity.csv"
    sim.to_csv(pair_csv, index=False, encoding="utf-8")
    echo(f"ANALYZE done → {pair_csv}")

    # Top一覧の例（総合・系列別）
    topN = sim.sort_values("total_sim", ascending=False).head(50)
    topN.to_csv(outdir / "top50_total.csv", index=False, encoding="utf-8")
    for mod in mods:
        col = f"{mod.NAME}_sim"
        if col in sim.columns:
            sim.sort_values(col, ascending=False).head(50)\
               .to_csv(outdir / f"top50_{mod.NAME}.csv", index=False, encoding="utf-8")

    return str(pair_csv)
