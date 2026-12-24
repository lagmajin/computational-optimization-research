# 履歴混合の方式比較 (SVGF / NRD 型 / 適応 β*)
#
# 同一入力列に対して、履歴の混ぜ方を変えて MSE・残像・時間差誤差を比べる。
# 状態量の定義は computational-finance-cg の docs/denoiser-state.md に対応:
#   固定 β: β のみ / SVGF: 履歴長 h / NRD: 履歴色と分散 / 適応: 直近窓の (K, Y)
#
#   julia --startup-file=no compare.jl

using Printf
using Random
using Statistics

const T = 60
const JUMP = 20
const SIGMA = 1.0
const W = 8       # 適応 β* の窓
const HMAX = 8    # SVGF の履歴長の上限
const CLAMP_K = 3.0

function make_sequence(seed; smooth = 0.1, jump = 1.0)
    rng = MersenneTwister(seed)
    mu = [sin(smooth * t) for t in 0:T-1]
    for t in JUMP:T-1
        mu[t+1] += jump
    end
    K = mu .+ SIGMA .* randn(rng, T)
    return mu, K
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

function run_scheme(mu, K, scheme)
    Y = zeros(T)
    Y[1] = K[1]
    h = 1
    Khist = Float64[K[1]]
    Yhist = Float64[Y[1]]
    for t in 2:T
        Kt = K[t]
        Yprev = Y[t-1]
        beta = 0.0
        if scheme == :none
            beta = 0.0
        elseif scheme == :fixed
            beta = 0.8
        elseif scheme == :svgf
            if abs(Kt - Yprev) > CLAMP_K * SIGMA
                h = 1
            else
                h = min(h + 1, HMAX)
            end
            beta = h / (h + 1)
            Yprev = Yprev
        elseif scheme == :nrd
            Yprev = clamp(Yprev, Kt - CLAMP_K * SIGMA, Kt + CLAMP_K * SIGMA)
            beta = 0.8
        elseif scheme == :adaptive
            push!(Khist, Kt)
            push!(Yhist, Yprev)
            length(Khist) > W && (popfirst!(Khist); popfirst!(Yhist))
            beta = beta_star(Khist, Yhist)
        end
        Y[t] = (1 - beta) * Kt + beta * Yprev
    end
    return Y
end

function metrics(mu, Y)
    mse = mean((Y .- mu) .^ 2)
    steady = mean((Y[1:JUMP] .- mu[1:JUMP]) .^ 2)
    ghost = maximum(abs.(Y[JUMP:min(JUMP+5, T)] .- mu[JUMP:min(JUMP+5, T)]))
    flicker = mean(diff(Y) .^ 2)
    return (mse = mse, steady = steady, ghost = ghost, flicker = flicker)
end

function main()
    schemes = (:none, :fixed, :svgf, :nrd, :adaptive)
    acc = Dict(s => (mse = Float64[], steady = Float64[], ghost = Float64[], flicker = Float64[]) for s in schemes)
    for seed in 1:20
        mu, K = make_sequence(seed)
        for s in schemes
            r = metrics(mu, run_scheme(mu, K, s))
            push!(acc[s].mse, r.mse); push!(acc[s].steady, r.steady)
            push!(acc[s].ghost, r.ghost); push!(acc[s].flicker, r.flicker)
        end
    end
    println("| scheme | MSE | 定常 MSE | 残像 (最大) | 時間差 |")
    println("|---|---:|---:|---:|---:|")
    for s in schemes
        d = acc[s]
        @printf("| %s | %.4f | %.4f | %.4f | %.4f |\n", s, mean(d.mse), mean(d.steady), mean(d.ghost), mean(d.flicker))
    end
    m(s, k) = mean(acc[s][k])
    # 履歴を使う方式は定常でノイズのみより良い
    for s in (:fixed, :svgf, :nrd, :adaptive)
        @assert m(s, :steady) < m(:none, :steady) (s, m(s, :steady), m(:none, :steady))
    end
    # 残像: NRD 型クランプは固定 β より小さい
    @assert m(:nrd, :ghost) < m(:fixed, :ghost)
    # 予想に反し、適応 β* は固定 β より良くならない (負の結果として記録する)
    @assert m(:adaptive, :mse) >= m(:fixed, :mse)
    @assert m(:adaptive, :ghost) >= m(:fixed, :ghost)
    println("\nすべての検査に合格")
end

main()
