# 01 Solvers & Preconditioning

線形ソルバ・前処理・多重格子・収束・混合精度を主題とする実験の索引。

該当する主な実験束は WMG-PCG / CG / PCG・Haar 多重解像度 V-cycle・FP32/FP64 前処理・
防御付き CG で、`benchmarks/poisson3d/` にある。

- 実験ノート: [../../benchmarks/poisson3d/note.md](../../benchmarks/poisson3d/note.md)
- コード・共通入力: [../../benchmarks/poisson3d/](../../benchmarks/poisson3d/)
  （`wmg_bench.jl`, `common_bench.jl`, `common_bench.py`, `wmg_selfcheck.jl`）

## なぜここにコードを移動しないか

`common_bench.jl` / `common_bench.py` は provable-skips / wavelet-render-research /
OzakiFluids の **3 リポ合同実験の共通入力**。外部リポジトリがパスを参照している可能性が
あるため、物理パス `benchmarks/poisson3d/` を維持し、索引とタグだけを `experiments/` に置く
（方針は [../README.md](../README.md)）。

tags: `linear-algebra`, `multigrid`, `preconditioning`, `cg-pcg`, `wavelets`, `haar`,
`mixed-precision`, `fluids`, `simd`, `memory`, `autotuning`
