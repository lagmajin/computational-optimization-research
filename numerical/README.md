# Numerical

精度と誤差保証を研究する部門。

## 対象

- 混合精度（fp64 / fp32 / fp16 / bf16 / fp8、整数）
- 丸め誤差・累積誤差の評価
- 誤差保証付き計算（区間演算、エラーフリー変換、補正付き和）
- 高速化と精度のトレードオフ
- 数値安定性（条件数、桁落ち、順序依存）

## 主な計測

- 誤差（絶対・相対・ULP）
- スループットと精度の関係
- 入力分布に対する誤差のばらつき

## 実験メモ

該当する実験は [`experiments/`](../experiments/README.md) の tag `numerical` / `mixed-precision` / `sampling` で索引。記録フォーマットは [docs/methodology.md](../docs/methodology.md)。
