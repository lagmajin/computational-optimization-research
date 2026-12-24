# Experiments 索引

研究を**問題・実験束の主題**ごとに束ねる場所。各フォルダは自己完結した実験単位
（`note.md` + コード + 結果）を置く。横断する技術軸（simd / memory / gpu / numerical /
algorithms / autotuning など）はタグと下の逆引き表で引き、実験束を複数フォルダへ分割しない。

層別の定義ディレクトリ（[`../simd/`](../simd/README.md) など 8 個）は技術タグの語彙と
研究範囲の定義として残し、実メモはこの `experiments/` 配下に集約する。

## 主題フォルダ索引

| フォルダ | 実験束 | 主なタグ | 物理パス / 旧パス |
|---|---|---|---|
| [01-solvers-preconditioning/](01-solvers-preconditioning/README.md) | 圧力 Poisson・WMG-PCG/CG/PCG・多重格子・前処理・混合精度 | linear-algebra, multigrid, preconditioning, cg-pcg, wavelets, mixed-precision, fluids, simd, memory | 本体は [`../benchmarks/poisson3d/`](../benchmarks/poisson3d/note.md)（**パス維持**） |
| [02-sampling-and-estimation/](02-sampling-and-estimation/same-sample-beta-selection.md) | 同一標本からの β 選択の楽観バイアス | sampling, estimation, statistics, bias, beta, rendering, denoising | `numerical/same-sample-beta-selection.md` から移動 |
| [03-rendering-and-denoising/](03-rendering-and-denoising/denoiser-history/note.md) | 履歴混合・再投影・SVGF/NRD/適応 β・デノイザ比較 | rendering, denoising, temporal-history, reproject, variance, beta, sampling | `benchmarks/denoiser-history/` から移動 |
| [04-ray-tracing-and-simd-geometry/](04-ray-tracing-and-simd-geometry/raytracing-bvh/baseline.md) | BVH/SAH/AVX2・球交差・AoS/SoA/AoSoA・レイパケット | raytracing, bvh, sah, avx2, simd, aos-soa, memory-layout, sphere-intersection | `benchmarks/raytracing-bvh/`, `benchmarks/simd-sphere/`, `simd/sphere-layout.md` を統合 |
| [05-fluids-and-simulation/](05-fluids-and-simulation/ozaki-d3q19-int-modes.md) | D3Q19 整数 LBM カーネル・レジスタ/spill・warp 分担 | fluids, lbm, gpu, cuda, integer-kernels, warp, memory-layout, pressure-poisson | `gpu/ozaki-d3q19-int-modes.md` から移動。圧力 Poisson は 01 の poisson3d と tag `fluids` で相互参照 |
| [06-wavelets-and-multiresolution/](06-wavelets-and-multiresolution/README.md) | Haar MRA・多重解像度（独立束はなく poisson3d 内） | wavelets, haar, mra, multigrid | 索引のみ。[`../benchmarks/poisson3d/note.md`](../benchmarks/poisson3d/note.md) へリンク |
| [07-cross-domain-and-methodology/](07-cross-domain-and-methodology/README.md) | 方法論・再現性・3 リポ共通入力契約 | methodology, reproducibility, shared-benchmark, cross-repo | 実ファイルは `docs/`, `benchmarks/` に維持し索引登録 |

## タグ / 層 逆引き

| 層ディレクトリ | タグ例 | 該当する実験 |
|---|---|---|
| [`../simd/`](../simd/README.md) | simd, avx2, fma, intrinsics | 04（BVH/球交差）、01/poisson3d（Haar・7 点 stencil の SIMD/メモリ最適化） |
| [`../memory/`](../memory/README.md) | memory-layout, aos-soa, bandwidth, allocation | 04（AoS/SoA/AoSoA、permutedims バッファ）、05（LBM AoSoA）、01/poisson3d（coarse_faces・face_fields） |
| [`../cache/`](../cache/README.md) | cache-locality, tiling, blocking | 04、01/poisson3d（連続アクセス・タイル相当のパッチ和） |
| [`../gpu/`](../gpu/README.md) | gpu, simt, cuda, warp, occupancy | 05（Ozaki D3Q19） |
| [`../compiler/`](../compiler/README.md) | compiler, codegen, ptxas, intrinsics | 04（AVX2/MSVC）、05（nvcc/ptxas/SASS） |
| [`../numerical/`](../numerical/README.md) | numerical, mixed-precision, fp32/fp64, integer-kernels, sampling, estimation, bias | 02、03、01/poisson3d（FP32 V-cycle・整数平滑化・防御 CG）、05（整数 LBM） |
| [`../algorithms/`](../algorithms/README.md) | algorithms, multigrid, preconditioning, raytracing, denoising, lbm, complexity | 01、03、04、05、06 |
| [`../autotuning/`](../autotuning/README.md) | autotuning, parameter-sweep, omega, joffset, nu, bins, SAH | 01/poisson3d（ω/joffset/ν 掃引）、04（SAH bins・BVH 幅） |

## 移行メモ（2026-12-24）

`git mv` で履歴を保持して移動。poisson3d のみ外部リポジトリ（provable-skips /
wavelet-render-research / OzakiFluids）との共通入力契約 `common_bench.jl` /
`common_bench.py` を含むため物理パス `benchmarks/poisson3d/` を維持し、この索引と
タグ表からリンクする。関連する議論はコミット `da22f25` 前後のセットアップ整理。

旧パス → 新パス:

- `benchmarks/denoiser-history/` → `experiments/03-rendering-and-denoising/denoiser-history/`
- `numerical/same-sample-beta-selection.md` → `experiments/02-sampling-and-estimation/`
- `benchmarks/raytracing-bvh/` → `experiments/04-ray-tracing-and-simd-geometry/raytracing-bvh/`
- `benchmarks/simd-sphere/` → `experiments/04-ray-tracing-and-simd-geometry/simd-sphere/`
- `simd/sphere-layout.md` → `experiments/04-ray-tracing-and-simd-geometry/simd-sphere/`
- `gpu/ozaki-d3q19-int-modes.md` → `experiments/05-fluids-and-simulation/`

移行後の実行確認（2026-12-24）: `03-rendering-and-denoising/denoiser-history/` の自己完結 Julia
3 本を新パスで実行し、いずれも「すべての検査に合格」と note の表を再現:
`compare.jl`（none 1.0320 / fixed 0.2072 / svgf 0.2504 / nrd 0.2076 / adaptive 0.2339）、
`compare_reproject.jl`（再投影誤差 σδ=0.0/0.3 の表、adaptive 0.2443 vs fixed 0.3560）、
`compare_spatial.jl`（空間フィルタ表、adaptive 0.0994 vs fixed 0.2161）。
poisson3d は物理パス非移動で `wmg_selfcheck.jl` が全項目機械精度。

記録フォーマットは [docs/methodology.md](../docs/methodology.md)、ベンチ規約は
[benchmarks/README.md](../benchmarks/README.md) を参照。
