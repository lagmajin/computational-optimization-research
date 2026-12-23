# Per-frame diagnosis of WMG at N=64 (or any N).
#
# For every frame it records
#   - WMG-PCG iterations (zero start),
#   - the V-cycle contraction ||r - A M r|| / ||r|| on a fixed deterministic r,
#   - the relative error of the approximate level diagonal against the exact
#     Rayleigh quotient psi_q^T A psi_q for a fixed basis coefficient per level.
#
# Run:
#   julia frame_diag.jl --N 64 --coeff var --frames 10

include("wmg_bench.jl")

function diag_errors(w, maxlevel)
    N = w.N
    out = []
    for ℓ in 0:min(w.J, maxlevel)
        M = N >> ℓ
        half = M >> 1
        idx = (half + (half >> 1), half + (half >> 1), half + (half >> 1))
        e = zeros(N, N, N)
        e[idx...] = 1
        exact = dot(e, w.Ahat(e))
        approx = w.diag[idx...]
        push!(out, (ℓ, approx, exact, (approx - exact) / exact))
    end
    return out
end

function contraction(w, fx, fy, fz)
    N = w.N
    r = Float64[(sin(i * 0.7548776662) + 0.3 * cos(i * 0.31)) for i in 1:N^3]
    r = reshape(r, N, N, N)
    Mr = wmg_precond(r, w)
    return norm(r .- apply_A(Mr, fx, fy, fz)) / norm(r)
end

function main()
    N = 64
    kind = "var"
    frames = 10
    i = 1
    while i <= length(ARGS)
        key = ARGS[i]
        if key == "--N"
            N = parse(Int, ARGS[i+1]); i += 2
        elseif key == "--coeff"
            kind = ARGS[i+1]; i += 2
        elseif key == "--frames"
            frames = parse(Int, ARGS[i+1]); i += 2
        else
            error("unknown argument $key")
        end
    end
    println("N=$N coeff=$kind frames=$frames")
    println("| frame | wmg iters | V-cycle contraction | diag rel err per level |")
    println("|---|---|---|---|")
    for frame in 0:frames-1
        a = coefficient_field(N, kind, frame)
        fx, fy, fz = face_fields(a)
        b = apply_A(exact_solution(N, frame), fx, fy, fz)
        w = make_wmg(a; nu=2, omega=1 / 2)
        _, it, _ = cg(b, v -> apply_A(v, fx, fy, fz), r -> wmg_precond(r, w), zeros(N, N, N), 1e-6, 1000)
        c = contraction(w, fx, fy, fz)
        de = diag_errors(w, 3)
        des = join([string(d[1], ":", round(d[4], sigdigits=2)) for d in de], " ")
        println("| $frame | $it | $(round(c, digits=3)) | $des |")
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
