# Self-checks for the WMG pieces (run: julia wmg_selfcheck.jl)
include("wmg_bench.jl")

N = 8
for kind in ("const", "var")
    # frame 8 has different x and z phases (frame 0 is accidentally x<->z symmetric)
    a = coefficient_field(N, kind, kind == "var" ? 8 : 0)
    w = make_wmg(a)

    u = randn(N, N, N)
    rt = maximum(abs.(haar3!(haar3!(copy(u); inverse=true, levels=w.J); levels=w.J) .- u))

    v = randn(N, N, N)
    sym = abs(dot(u, w.Ahat(v)) - dot(w.Ahat(u), v))

    # exact diagonal of A_hat by probing every basis vector
    d = zeros(N, N, N)
    e = zeros(N, N, N)
    for idx in CartesianIndices(e)
        fill!(e, 0)
        e[idx] = 1
        d[idx] = dot(e, w.Ahat(e))
    end
    diag_rel = maximum(abs.(d .- w.diag)) / maximum(abs.(d))

    # new block-based level operator must equal P^T Ahat P
    lev_err = 0.0
    for ℓ in 0:w.J
        M = N >> ℓ
        v = randn(M, M, M)
        full = zeros(N, N, N)
        full[1:M, 1:M, 1:M] .= v
        old = w.Ahat(full)[1:M, 1:M, 1:M]
        new = apply_level(w, ℓ, v)
        lev_err = max(lev_err, maximum(abs.(old .- new)))
    end

    # coarse operator: fast assembly vs P^T Ahat P by probing every unit vector
    Ac_ref = zeros(w.K^3, w.K^3)
    e2 = zeros(w.K, w.K, w.K)
    full = zeros(N, N, N)
    for idx in 1:w.K^3
        fill!(e2, 0)
        e2[idx] = 1
        fill!(full, 0)
        full[1:w.K, 1:w.K, 1:w.K] .= e2
        Ac_ref[:, idx] = vec(w.Ahat(full)[1:w.K, 1:w.K, 1:w.K])
    end
    coarse_err = maximum(abs.(Ac_ref .- Matrix(w.Acoarse)))

    println("kind=$kind  roundtrip=$rt  symmetry=$sym  diag_rel_err=$diag_rel  level_op_err=$lev_err  coarse_err=$coarse_err")
    println("  exact diag range: $(minimum(d)) .. $(maximum(d))")
end
