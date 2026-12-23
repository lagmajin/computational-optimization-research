# 時間履歴 + 空間フィルタの比較 (SVGF / NRD 型 / 適応 β*)
#
# 1 次元 32 画素の画像列。各画素で時間混合した後、エッジ停止付き
# バイラテラル（半径 2、値の差で重み）を 1 回かける。
# 空間フィルタが各方式の MSE とエッジ近傍の誤差をどう変えるかを見る。
#
#   julia --startup-file=no compare_spatial.jl

using Printf
using Random
using Statistics

const P = 32
const T = 30
const SIGMA = 1.0
const W = 8
const HMAX = 8

function scene(p, t)
    x = p + 0.05 * t
    return sin(0.15 * x) + (x > 16 ? 1.5 : 0.0)   # x=16 にエッジ
end

function beta_star(Kw, Yw)
    length(Kw) < 4 && return 0.5
    mK = mean(Kw); mY = mean(Yw)
    VK = var(Kw); VY = var(Yw); C = cov(Kw, Yw); b = mY - mK
    den = VK + VY - 2C + b^2
    return den <= 1e-12 ? 0.5 : clamp((VK - C) / den, 0.0, 1.0)
end

function temporal(K, delta, g, scheme)
    Y = zeros(P, T)
    Y[:, 1] = K[:, 1]
    h = ones(Int, P)
    Khist = [Float64[K[p, 1]] for p in 1:P]
    Yhist = [Float64[Y[p, 1]] for p in 1:P]
    for t in 2:T
        for p in 1:P
            Yc = Y[p, t-1] + delta[p, t] * g[p, t]
            beta = 0.0
            if scheme == :fixed
                beta = 0.8
            elseif scheme == :svgf
                h[p] = abs(K[p, t] - Yc) > 3 * SIGMA ? 1 : min(h[p] + 1, HMAX)
                beta = h[p] / (h[p] + 1)
            elseif scheme == :nrd
                Yc = clamp(Yc, K[p, t] - 3 * SIGMA, K[p, t] + 3 * SIGMA)
                beta = 0.8
            elseif scheme == :adaptive
                push!(Khist[p], K[p, t]); push!(Yhist[p], Yc)
                length(Khist[p]) > W && (popfirst!(Khist[p]); popfirst!(Yhist[p]))
                beta = beta_star(Khist[p], Yhist[p])
            end
            Y[p, t] = (1 - beta) * K[p, t] + beta * Yc
        end
    end
    return Y
end

function spatial(Y, sigma_r=1.5, radius=2)
    Z = copy(Y)
    for t in 2:T, p in 1:P
        num = 0.0; den = 0.0
        for q in max(1, p-radius):min(P, p+radius)
            wgt = exp(-(Y[p, t] - Y[q, t])^2 / (2 * sigma_r^2))
            num += wgt * Y[q, t]; den += wgt
        end
        Z[p, t] = num / den
    end
    return Z
end

function spatial_var(Y, varp, radius=2, k=4.0)
    Z = copy(Y)
    for t in 2:T, p in 1:P
        num = 0.0; den = 0.0
        sig2 = k * max(varp[p], 1e-6)
        for q in max(1, p-radius):min(P, p+radius)
            wgt = exp(-(Y[p, t] - Y[q, t])^2 / (2 * sig2))
            num += wgt * Y[q, t]; den += wgt
        end
        Z[p, t] = num / den
    end
    return Z
end

function main()
    rng = MersenneTwister(99)
    mu = [scene(p, t) for p in 1:P, t in 1:T]
    K = mu .+ SIGMA .* randn(rng, P, T)
    delta = 0.3 .* randn(rng, P, T)
    g = [0.15 * cos(0.15 * (p + 0.05 * t)) + (abs(p + 0.05t - 16) < 1 ? 5.0 : 0.0) for p in 1:P, t in 1:T]
    println("| scheme | MSE（時間のみ） | MSE（固定 σr） | MSE（分散ガイド） | エッジ近傍（固定） | エッジ近傍（分散ガイド） |")
    println("|---|---:|---:|---:|---:|---:|")
    res = Dict()
    for s in (:fixed, :svgf, :nrd, :adaptive)
        Y = temporal(K, delta, g, s)
        Z = spatial(Y)
        varp = [var(K[p, :]) for p in 1:P]
        Z2 = spatial_var(Y, varp)
        e = mean((Y .- mu) .^ 2)
        ez = mean((Z .- mu) .^ 2)
        # エッジ (x=16) の周辺 2 画素
        edge = 15:18
        ee = mean((Y[edge, :] .- mu[edge, :]) .^ 2)
        eez = mean((Z[edge, :] .- mu[edge, :]) .^ 2)
        ez2 = mean((Z2 .- mu) .^ 2)
        eez2 = mean((Z2[edge, :] .- mu[edge, :]) .^ 2)
        res[s] = (e=e, ez=ez, ee=ee, eez=eez)
        @printf("| %s | %.4f | %.4f | %.4f | %.4f | %.4f |\n", s, e, ez, ez2, ee, eez2)
    end
    for s in (:fixed, :svgf, :nrd, :adaptive)
        @assert res[s].ez < res[s].e (s, res[s])
    end
    @printf("\n全体 MSE: adaptive %.4f vs fixed %.4f（空間込み）\n", res[:adaptive].ez, res[:fixed].ez)
    println("すべての検査に合格")
end

main()
