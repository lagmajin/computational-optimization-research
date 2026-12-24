# 06 Wavelets & Multiresolution

Haar MRA・多重解像度・ウェーブレット前処理を主題とする実験の索引。

独立した実験束はなく、Haar 変換・WMG V-cycle・詳細/粗部分空間の話題はすべて
poisson3d の WMG-PCG 実験に含まれる。

- 実験ノート: [../../benchmarks/poisson3d/note.md](../../benchmarks/poisson3d/note.md)
- コード: [../../benchmarks/poisson3d/wmg_bench.jl](../../benchmarks/poisson3d/wmg_bench.jl)
  （`haar3!`, `wmg_precond`, `vcycle!`, `coarse_faces`, `diagonal_hat`）

poisson3d は 3 リポ共通入力契約のため物理パス `benchmarks/poisson3d/` を維持する
（[../01-solvers-preconditioning/README.md](../01-solvers-preconditioning/README.md) 参照）。

tags: `wavelets`, `haar`, `mra`, `multiresolution`, `multigrid`, `preconditioning`
