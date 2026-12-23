# Self-checks for the WMG pieces (run: julia wmg_selfcheck.jl)
include("wmg_bench.jl")

N = 8
for kind in ("const", "var")
    a = coefficient_field(N, kind, 0)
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

    println("kind=$kind  roundtrip=$rt  symmetry=$sym  diag_rel_err=$diag_rel")
    println("  exact diag range: $(minimum(d)) .. $(maximum(d))")
end
