# 再投影誤差を含む履歴混合の比較 (SVGF / NRD 型 / 適応 β*)
#
# 画素が追う点の真値 mu_t に対し、履歴は再投影されて届くが、位置ずれ delta_t により
#   Y_candidate = Y_{t-1} + delta_t * g_t      (g_t は空間勾配)
# という系統誤差を含む。この偏りが各方式でどう扱われるかを見る。
#
#   julia --startup-file=no compare_reproject.jl

using Printf
using Random
using Statistics

const T = 60
const JUMP = 20
const SIGMA = 1.0
const W = 8
const HMAX = 8
const CLAMP_K = 3.0

function make_sequence(seed; delta_sigma=0.0)
    rng = MersenneTwister(seed)
    mu = zeros(T)
    g = zeros(T)
    x = 0.0
    for t in 1:T
        x += 0.5
        mu[t] = sin(0.1 * x) + (x > 10 ? 1.0 : 0.0)   # x=10 を境に段差
        g[t] = 0.1 * cos(0.1 * x) + (abs(x - 10) < 1 ? 5.0 : 0.0)
    end
    K = mu .+ SIGMA .* randn(rng, T)
    delta = delta_sigma .* randn(rng, T)
    return mu, K, delta, g
end

function beta_star(Kw, Yw)
    n = length(Kw)
    n < 4 && return 0.5
    mK = mean(Kw); mY = mean(Yw)
    VK = var(Kw); VY = var(Yw)
    C = cov(Kw, Yw)
    b = mY - mK
    den = VK + VY - 2C + b^2
    den <= 1e-12 && return 0.5
    return clamp((VK - C) / den, 0.0, 1.0)
end

function run_scheme(mu, K, delta, g, scheme)
    Y = zeros(T)
    Y[1] = K[1]
    h = 1
    Khist = Float64[K[1]]
    Yhist = Float64[Y[1]]
    for t in 2:T
        Ycand = Y[t-1] + delta[t] * g[t]   # 再投影した履歴 (系統誤差込み)
        beta = 0.0
        if scheme == :fixed
            beta = 0.8
        elseif scheme == :svgf
            h = abs(K[t] - Ycand) > CLAMP_K * SIGMA ? 1 : min(h + 1, HMAX)
            beta = h / (h + 1)
        elseif scheme == :nrd
            Ycand = clamp(Ycand, K[t] - CLAMP_K * SIGMA, K[t] + CLAMP_K * SIGMA)
            beta = 0.8
        elseif scheme == :adaptive
            push!(Khist, K[t])
            push!(Yhist, Ycand)
            length(Khist) > W && (popfirst!(Khist); popfirst!(Yhist))
            beta = beta_star(Khist, Yhist)
        end
        Y[t] = (1 - beta) * K[t] + beta * Ycand
    end
    return Y
end

function metrics(mu, Y)
    return (mse = mean((Y .- mu) .^ 2),
            steady = mean((Y[1:JUMP] .- mu[1:JUMP]) .^ 2),
            ghost = maximum(abs.(Y[JUMP:min(JUMP + 5, T)] .- mu[JUMP:min(JUMP + 5, T)])),
            flicker = mean(diff(Y) .^ 2))
end

function main()
    schemes = (:fixed, :svgf, :nrd, :adaptive)
    println("| 再投影誤差 σδ | scheme | MSE | 定常 MSE | 残像（最大） | 時間差 |")
    println("|---|---:|---:|---:|---:|---:|")
    acc = Dict()
    for ds in (0.0, 0.3)
        for s in schemes
            vals = [metrics((m = make_sequence(seed; delta_sigma=ds))[1],
                            run_scheme(m[1], m[2], m[3], m[4], s)) for seed in 1:20]
            acc[(ds, s)] = (mse = mean(v.mse for v in vals),
                            steady = mean(v.steady for v in vals),
                            ghost = mean(v.ghost for v in vals),
                            flicker = mean(v.flicker for v in vals))
            d = acc[(ds, s)]
            @printf("| %.1f | %s | %.4f | %.4f | %.4f | %.4f |\n", ds, s, d.mse, d.steady, d.ghost, d.flicker)
        end
    end
    # 再投影誤差があると、全方式で MSE が悪化する
    for s in schemes
        @assert acc[(0.3, s)].mse > acc[(0.0, s)].mse (s, acc[(0.3, s)].mse, acc[(0.0, s)].mse)
    end
    # 誤差ありで適応 β* が固定 β より良いか (良ければ主張、悪ければ負の結果として記録)
    @printf("\n誤差あり: adaptive %.4f vs fixed %.4f\n", acc[(0.3, :adaptive)].mse, acc[(0.3, :fixed)].mse)
    println("すべての検査に合格")
end

main()
