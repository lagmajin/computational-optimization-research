# Cache

キャッシュ階層と局所性を研究する部門。

## 対象

- タイル化（blocking / loop tiling）
- キャッシュライン・セット・連想度の影響
- 空間的・時間的局所性の作り方
- false sharing、prefetch、non-temporal アクセス
- データサイズと階層（L1/L2/L3）の関係

## 主な計測

- キャッシュミス率
- 実効帯域
- タイルサイズごとの実行時間

## 実験メモ

該当する実験は [`experiments/`](../experiments/README.md) の tag `cache-locality` / `tiling` で索引。記録フォーマットは [docs/methodology.md](../docs/methodology.md)。
