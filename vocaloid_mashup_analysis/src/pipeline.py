# src/pipeline.py
"""
入口スクリプト：extract / analyze / all
- config.yaml を読み、パスやモードを渡す
- --mp3-dir / --outdir / --features で上書き可能
"""
import os
import argparse
from pathlib import Path

from core.utils.base import load_config, echo
from core.extract import run_extract
from core.analyze_series import run_analyze

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)  # 迷子防止

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["extract", "analyze", "all"], help="which stage to run")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--mp3-dir", default=None, help="override mp3 dir")
    ap.add_argument("--outdir", default=None, help="override outputs dir")
    ap.add_argument("--features", default=None, help="use existing features.csv")
    args = ap.parse_args()

    cfg = load_config(args.config)

    # CLI で上書き
    if args.mp3-dir is not None:
        cfg["paths"]["mp3_dir"] = args.mp3_dir
    if args.outdir is not None:
        cfg["paths"]["outdir"] = args.outdir

    mp3_dir = cfg["paths"]["mp3_dir"]
    outdir  = cfg["paths"]["outdir"]
    features_csv = args.features or str(Path(outdir) / "features.csv")

    Path(outdir).mkdir(parents=True, exist_ok=True)

    if args.cmd in ("extract", "all"):
        features_csv = str(Path(outdir) / "features.csv")
        features_csv = run_extract(mp3_dir=mp3_dir, out_csv=features_csv, config=cgf_or_none(cfg))
        if features_csv is None:
            echo("extract failed.")
            return

    if args.cmd in ("analyze", "all"):
        run_analyze(features_csv=features_csv, outdir=outdir, config=cgf_or_none(cfg))

def cgf_or_none(cfg):
    # Windows の並列時に pickling で問題が出ないよう、必要最低限のdictだけ渡す
    # （今回はそのまま渡してOKだが、将来巨大になったら絞る）
    return cfg

if __name__ == "__main__":
    main()
