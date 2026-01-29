🎵 Mashup Analysis Pipeline – 使用ガイド
📁 ディレクトリ構成（推奨）
project/
  src/
    core/
      extract_ext.py        # 音響特徴量抽出
      pair_similarity.py    # 全ペア類似度算出
      analyze_series.py     # 系列ごとの分析（リズム/和音/音色/音量）
    pipeline.py             # 実行用メインスクリプト
  data/
    mp3/                    # 対象となる音源（mp3, wav）
  outputs/
    features.csv
    pair_similarity.csv
    pair_top50.csv
    series_similarity.csv
    ablation_series.csv
  README_Usage.txt          # ←このファイル

🧠 プログラム概要

このプロジェクトは、
ボカロ曲や他の音源のマッシュアップ適性を数値的に比較・分析するためのPythonパイプライン です。

⚙️ 処理の流れ
ステップ	ファイル	主な処理	出力
①	extract_ext.py	各曲の音響特徴量を抽出（BPM・Key・音色など）	outputs/features.csv
②	pair_similarity.py	全ペアの曲を比較し、系列別・総合の類似度を算出	outputs/pair_similarity.csv, pair_top50.csv
③	analyze_series.py	系列ごとの比較＋系列除去テスト（アブレーション）	outputs/series_similarity.csv, ablation_series.csv
💻 実行方法
1️⃣ 事前準備

data/mp3/ に対象となる音源ファイル（mp3 or wav）を配置

ライブラリ依存関係をインストール：

pip install -r requirements.txt

2️⃣ 個別実行（Anaconda Prompt または ターミナル）
特徴量抽出（①）
python src/core/extract_ext.py


出力: outputs/features.csv

類似度算出（②）
python src/core/pair_similarity.py


または、他の場所から関数として呼び出す場合：

from core import pair_similarity
pair_similarity.run(features_csv="outputs/features.csv", outdir="outputs")


出力:

pair_similarity.csv（全ペア）

pair_top50.csv（上位50組）

系列分析（③）
python src/core/analyze_series.py


または：

from core import analyze_series
analyze_series.run(features_csv="outputs/features.csv", outdir="outputs")


出力:

series_similarity.csv（系列ごとの比較）

ablation_series.csv（系列除去時の順位変動）

3️⃣ 一括実行（pipeline方式）
python src/pipeline.py all


個別実行も可能：

python src/pipeline.py extract
python src/pipeline.py pair
python src/pipeline.py analyze

🧾 出力ファイルの見方
features.csv

各曲ごとの基礎データ。
主な列：

bpm: テンポ

beat_corr: リズム周期性

spec_centroid_mean: 音色の明るさ

spec_bandwidth_mean: 音域の広がり

rms_mean: 音圧の平均

key_tonic: 調性（C=0〜B=11）

key_mode: メジャー=1, マイナー=0

key_conf: キー判定の確信度

pair_similarity.csv / pair_top50.csv

全曲ペアの距離・類似度を記録。
主な列：

列名	内容
delta_bpm	BPMの差（整数比補正あり）
delta_beat	リズム周期の差
key_distance_eff	和音の距離（五度圏＋モード差）
delta_centroid / delta_bandwidth	音色の差（スペクトル系）
delta_rms	音量の差
rhythm_sim / harmony_sim / timbre_sim / loudness_sim	系列別類似度（0〜1）
total_sim	総合類似度（0〜1）
series_similarity.csv

系列別スコア＋総合スコアを記録。
後の分析や可視化（ヒートマップ等）に使用。

ablation_series.csv

どの系列が総合スコアにどれだけ影響しているかを示す。
kendall_tau が高い系列ほど、全体の順位に寄与が大きい。

📈 推奨活用例

系列別に似た曲ペアを抽出して実際にマッシュアップ実験

BPM・キーが異なるけど「timbre_sim」が高い組を探す

ablation_series.csv を用いて「何を重視すべきか」を再評価

将来的には「構造・和声進行」などの新系列を追加して発展可能

🧩 補足

実験中に .csv に NaN が出る場合は、該当曲が正しく解析できなかった可能性あり。

MP3ではなくWAVに変換すると解析精度が向上。

曲名や日本語タイトルが文字化けした場合は、ExcelではなくUTF-8対応エディタで確認。