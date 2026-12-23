# 3D 圧力 Poisson 共通ベンチマーク

3リポジトリ合同実験の共通入力仕様（provable-skips #19 / wavelet-render-research #12 / OzakiFluids #7）。

## 問題

単位立方体 Ω = (0,1)³、同次 Dirichlet 境界、内部 N³ 点。

```
A = -div(a grad)          (a > 0)
h = 1 / (N + 1)
A u = b,  b = A x_true      (既知解から右辺を生成)
```

## 規約（独立に再現するための定義）

- 添字: `i = (k*N + r)*N + c`（`c` = x が最速、`r` = y、`k` = z）
- セル係数 `a[k,r,c]` はセル中心 `((c+0.5)h, (r+0.5)h, (k+0.5)h)` の値
- 面係数: 隣接 2 セルの算術平均。境界面は境界セルの値をそのまま使う（ゴーストセルを同値とみなす）
- 作用素: `(Au)_i = Σ_faces f·u_i − Σ_faces f·u_neighbour`、領域外は `u = 0`（Dirichlet）
- 収束判定: 独立に FP64 で再計算した `||b − Ax||₂ / ||b||₂ ≤ 1e−6`（実用精度 1e−3 も別表）

## フレーム系列

30 フレーム。係数場と厳密解はフレームごとにゆっくり移動し、フレーム 15 に急な衝突（局所的な強い源）を入れる。

- `const`: `a = 1`
- `var`: `a = max(1 + 0.7 sin(2π(x+0.1t)) cos(2πy) sin(2π(z−0.05t)), 0.05)`
- 厳密解: `x_true = sin(πx) sin(πy) sin(πz) (1 + 0.3 sin(2π(x+0.04t)))`、フレーム 15 のみ中心に幅 0.1 のガウス山を加算

前フレーム解は各方式自身の前フレームの解（同じ許容値で解いたもの）を使う。

## 実装

- `common_bench.py`: Python 版（フォールバック）
- `common_bench.jl`: Julia 版（優先。Julia 1.13.5 で検証済み、N=8 で Python と反復数が一致）

```
julia common_bench.jl --N 16 32 --coeff const var --frames 30 --repeats 3
python common_bench.py --N 16 32 --coeff const var --frames 30 --repeats 3
```

- 計時は同じフレームを複数回実行した最短値。N > 32 は 1 回。
- 反復数は収束判定を満たした反復数（初期値がすでに許容内なら 0）。
- 時間はマシン依存なので、方式間の比較は反復数を主指標にする。
