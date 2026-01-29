# src/core/extract.py
"""
抽出フェーズ：MP3群から特徴量を抽出して features.csv を出力
- series/*.py の extract() を呼び出して dict.update
- STFT/Chroma/Onset は1曲内で共有して高速化
- 並列実行に対応（config.parallel_workers）
"""
import os
import json
import pandas as pd
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp

from core.utils.base import load_config, echo, safe_load, compute_stft, onset_env, chroma_cqt
from core.series import load_series_modules

def _extract_one(path, cfg_dict, series_names):
    """サブプロセスで走る1曲単位の抽出ワーカー"""
    from core.series import load_series_modules  # 子プロセスでもimport可
    cfg = cfg_dict
    mode = cfg.get("mode", {})
    sr = mode.get("sr", 16000)
    hop = mode.get("hop", 1024)
    max_dur = mode.get("max_duration_sec", 0)

    try:
        y, sr = safe_load(path, sr=sr, mono=True, max_duration_sec=max_dur)
        # 曲内の共通前計算
        S = compute_stft(y, hop=hop)
        oe = onset_env(y, sr)
        ch = chroma_cqt(y, sr, hop=hop)

        ctx = {
            "hop": hop,
            "S": S,
            "onset_env": oe,
            "chroma": ch,
            "use_fast_melody": mode.get("use_fast_melody", True),
            "structure_step": mode.get("structure_step", 4),
            "structure_k": mode.get("structure_k", 6),
            "weights": cfg.get("weights", {})
        }

        mods = load_series_modules(series_names)
        feat = {"track": os.path.basename(path), "path": str(path)}
        for mod in mods:
            feat.update(mod.extract(y, sr, ctx))
        return feat
    except Exception as e:
        return {"track": os.path.basename(path), "path": str(path), "error": str(e)}

def run_extract(mp3_dir, out_csv, config=None):
    cfg = config or load_config()
    mp3_dir = Path(mp3_dir).expanduser().resolve()
    out_csv = Path(out_csv).expanduser().resolve()
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    files = sorted([p for p in mp3_dir.glob("*.mp3")])
    if not files:
        echo(f"ERROR: mp3 not found in {mp3_dir}")
        return None

    echo(f"EXTRACT start: {len(files)} files")
    series_names = cfg.get("enabled_series", [])
    workers = cfg.get("parallel_workers", "auto")
    if workers == "auto":
        workers = max(1, (mp.cpu_count() - 1))
    else:
        workers = int(workers)

    results = []
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_extract_one, str(p), cfg, series_names) for p in files]
            for ft in as_completed(futs):
                results.append(ft.result())
    else:
        for p in files:
            results.append(_extract_one(str(p), cfg, series_names))

    df = pd.DataFrame(results)
    df.to_csv(out_csv, index=False, encoding="utf-8")
    echo(f"EXTRACT done → {out_csv}")
    return str(out_csv)
