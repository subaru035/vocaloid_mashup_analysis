# Vocaloid Mashup Analysis (Hobby Research Kit)

目的: 30曲前後のMP3（inst中心）から基本特徴量を抽出し、
曲ペアごとの「マッシュアップ適性」を “BPM / Key / 帯域” 等の軸で可視化。

## 使い方
1) data/mp3/ に解析したい mp3 を入れる
2) 依存インストール:
   pip install -r requirements.txt
   （ffmpeg も必要。conda install -c conda-forge ffmpeg 等）
3) 特徴量抽出:
   python src/extract_features.py
   → outputs/features.csv
4) ペア類似度＆可視化:
   python src/pair_similarity.py
   → outputs/pair_similarity.csv / scatter_*.png

## 出力列（抜粋）
- bpm: 推定BPM（中央値）
- key_tonic: 0-11（C=0）
- key_mode: 0=minor, 1=major
- spec_centroid_mean: スペクトル重心の平均(Hz)
- spec_bandwidth_mean: 帯域幅の平均(Hz)
- rms_mean: RMS平均
- beat_corr: 拍周期近傍の自己相関ピーク強度（0〜1目安）

（注意）スコアは参考値。最終判断は耳で。
