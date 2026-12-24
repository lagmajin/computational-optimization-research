# Memory

データレイアウトとメモリ帯域を研究する部門。

## 対象

- AoS（Array of Structs）
- SoA（Struct of Arrays）
- AoSoA（ハイブリッド）
- 圧縮表現と展開コスト
- アラインメント、パディング、ストライド
- メモリアロケーションと再利用

## 主な計測

- 帯域（GB/s）
- アクセス回数・キャッシュミス
- レイアウト変更前後のスループット

## 実験メモ

該当する実験は [`experiments/`](../experiments/README.md) の tag `memory-layout` / `aos-soa` で索引。記録フォーマットは [docs/methodology.md](../docs/methodology.md)。
