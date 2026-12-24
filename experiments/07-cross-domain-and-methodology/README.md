# 07 Cross-domain & Methodology

層や問題領域を越えた共通基盤・再現性・合同実験の契約を置く索引。実ファイルは
リンク先の物理位置にあり、このフォルダには複製しない。

- 研究方法論（問い → ベースライン計測 → 1 変更 → 記録 → 再検証）:
  [../../docs/methodology.md](../../docs/methodology.md)
- ベンチマーク規約・環境記録テンプレート・`results/` 規約:
  [../../benchmarks/README.md](../../benchmarks/README.md)
- 3 リポ共通入力（圧力 Poisson、単位立方体・同次 Dirichlet・可変係数・30 フレーム）:
  [common_bench.jl](../../benchmarks/poisson3d/common_bench.jl) /
  [common_bench.py](../../benchmarks/poisson3d/common_bench.py) /
  [仕様 README](../../benchmarks/poisson3d/README.md) /
  [実験ノート](../../benchmarks/poisson3d/note.md)
- 層別トピック定義（tag 語彙）:
  [simd](../../simd/README.md), [memory](../../memory/README.md), [cache](../../cache/README.md),
  [gpu](../../gpu/README.md), [compiler](../../compiler/README.md),
  [numerical](../../numerical/README.md), [algorithms](../../algorithms/README.md),
  [autotuning](../../autotuning/README.md)

tags: `methodology`, `reproducibility`, `shared-benchmark`, `cross-repo`, `common-input`
