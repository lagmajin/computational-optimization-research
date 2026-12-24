# Autotuning

ハードウェアごとの最適構成を探索する部門。

## 対象

- パラメータ探索（タイルサイズ、スレッド数、unroll 幅、ベクトル幅）
- 探索戦略（グリッド、ランダム、ベイズ、遺伝的アルゴリズム）
- ハードウェア特徴の取得とモデル化
- 計測ノイズの扱いと早期打ち切り
- チューニング結果のキャッシュと再現性

## 主な計測

- 探索空間のサイズと探索時間
- 最良構成のスループット
- ハードウェア間での最適構成の一致率

## 実験メモ

該当する実験は [`experiments/`](../experiments/README.md) の tag `autotuning` / `parameter-sweep` で索引。記録フォーマットは [docs/methodology.md](../docs/methodology.md)。
