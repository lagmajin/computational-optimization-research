# Computational Optimization Research

計算の「速さ」を分解して研究するためのリポジトリ。
ハードウェア、コンパイラ、数値、アルゴリズムの各レイヤーで、何がボトルネックになり、どこまで削れるかを実験・計測・記録する。

## 研究部門

| 研究部門 | 内容 |
| --- | --- |
| [SIMD](simd/) | AVX2・FMA・自動ベクトル化 |
| [Memory](memory/) | AoS・SoA・AoSoA・圧縮 |
| [Cache](cache/) | タイル化・キャッシュ最適化 |
| [GPU](gpu/) | Warp・レジスタ・共有メモリ |
| [Compiler](compiler/) | 数式変換・命令削減 |
| [Autotuning](autotuning/) | ハードウェア別の最適構成探索 |
| [Numerical](numerical/) | 混合精度・誤差保証 |
| [Algorithms](algorithms/) | 計算量そのものの削減 |

## 基本方針

- **計測が先**: 最適化は必ずベースライン計測から始める。推測で速くしない。
- **再現可能**: ハードウェア、コンパイラ、フラグ、入力データを記録に残す。
- **比較可能**: 変更は 1 つずつ。ベンチマークは同一条件で回す。
- **限界を知る**: 理論値（演算強度、メモリ帯域、Roofline）と実測を常に照らす。

詳しい進め方は [docs/methodology.md](docs/methodology.md)、ベンチマークの置き場は [benchmarks/](benchmarks/) を参照。

## ディレクトリ構成

```
.
├── simd/          # ベクトル化・命令レベル最適化
├── memory/        # データレイアウト・メモリ帯域
├── cache/         # 階層・タイル化・局所性
├── gpu/           # SIMT・Warp・レジスタ・共有メモリ
├── compiler/      # 数式変換・コード生成・命令削減
├── autotuning/    # 探索・ハードウェア適応
├── numerical/     # 精度・誤差保証・混合精度
├── algorithms/    # 計算量削減
├── benchmarks/    # 共通ベンチマークと計測結果
└── docs/          # 方法論・記録フォーマット
```

## ライセンス

[MIT](LICENSE)
