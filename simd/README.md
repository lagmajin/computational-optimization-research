# SIMD

ベクトル化と命令レベルの並列性を研究する部門。

## 対象

- AVX2 / AVX-512 の命令選択
- FMA（融合積和）の活用と精度への影響
- 自動ベクトル化が効く条件・効かない条件
- データ依存、分岐、マスク処理
- intrinsics とコンパイラ自動生成の比較

## 主な計測

- スループット（要素/秒、FLOP/s）
- 命令数・命令あたりの要素数
- ベクトル化率（コンパイラレポート）

## 実験メモ

該当する実験は [`experiments/`](../experiments/README.md) の tag `simd` / `avx2` で索引。記録フォーマットは [docs/methodology.md](../docs/methodology.md)。
