# Compiler

数式変換とコード生成を研究する部門。

## 対象

- 数式の書き換え（因数分解、展開、共通部分式、強度低減）
- ループ変換（融合、分割、交換、展開、アンロール）
- 命令削減とレジスタプレッシャーのトレードオフ
- コンパイラフラグの差分（-O2 / -O3 / -march / LTO / PGO）
- 生成アセンブリの比較

## 主な計測

- 命令数・命令種別
- 実行時間とコードサイズ
- コンパイラ別・フラグ別の比較

## 実験メモ

該当する実験は [`experiments/`](../experiments/README.md) の tag `compiler` / `codegen` で索引。記録フォーマットは [docs/methodology.md](../docs/methodology.md)。
