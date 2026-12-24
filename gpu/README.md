# GPU

SIMT 実行モデルと GPU 固有の資源を研究する部門。

## 対象

- Warp / wavefront の実行と分岐の影響
- レジスタ使用量と occupancy
- 共有メモリのバンク競合・レイアウト
- グローバルメモリアクセスの合流（coalescing）
- 同期、atomic、メモリ順序
- カーネル分割と融合

## 主な計測

- カーネル時間
- occupancy、レジスタ数、共有メモリ使用量
- メモリ帯域と演算スループット

## 実験メモ

該当する実験は [`experiments/`](../experiments/README.md) の tag `gpu` / `cuda` / `simt` で索引。記録フォーマットは [docs/methodology.md](../docs/methodology.md)。
