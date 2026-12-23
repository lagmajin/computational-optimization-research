# Fixed-point smoothing inside WMG, with a flexible outer solver.
#
# The finest-level smoothing state is rounded to a fixed-point grid (Int32 or
# Int64) after every sweep. The scale is carried across V-cycles (integer
# state carry-over) or reset per V-cycle (reconvert). Rounding makes the
# preconditioner nonlinear, so both the floating-point and integer variants
# are run with FGMRES(30) for a fair comparison.
#
# Run:
#   julia int_bench.jl --N 16 --frames 5

include("wmg_bench.jl")

using LinearAlgebra

# Restarted right-preconditioned FGMRES.
function fgmres(b, apply, pre, x0, tol, maxiter, m)
    x = copy(x0)
    r = b .- apply(x)
    nb = norm(b)
    beta = norm(r)
    it_total = 0
    while it_total < maxiter && beta / nb > tol
        V = [copy(r) ./ beta]
        Z = Vector{Array{Float64, 3}}()
        H = zeros(m + 1, m)
        g = zeros(m + 1)
        g[1] = beta
        cs = zeros(m)
        sn = zeros(m)
        k_used = 0
        for j in 1:m
            z = pre(V[j])
            push!(Z, z)
            w = apply(z)
            for i in 1:j
                H[i, j] = dot(w, V[i])
                w .-= H[i, j] .* V[i]
            end
            H[j+1, j] = norm(w)
            hnorm = H[j+1, j]
            for i in 1:j-1
                t = cs[i] * H[i, j] + sn[i] * H[i+1, j]
                H[i+1, j] = -sn[i] * H[i, j] + cs[i] * H[i+1, j]
                H[i, j] = t
            end
            denom = hypot(H[j, j], H[j+1, j])
            cs[j] = H[j, j] / denom
            sn[j] = H[j+1, j] / denom
            H[j, j] = denom
            H[j+1, j] = 0.0
            g[j+1] = -sn[j] * g[j]
            g[j] = cs[j] * g[j]
            it_total += 1
            k_used = j
            if abs(g[j+1]) / nb < tol || it_total >= maxiter || hnorm == 0.0
                break
            end
            push!(V, w ./ hnorm)
        end
        y = H[1:k_used, 1:k_used] \ g[1:k_used]
        for i in 1:k_used
            x .+= y[i] .* Z[i]
        end
        r = b .- apply(x)
        beta = norm(r)
    end
    return x, it_total, beta / nb
end

function run_int(N, kind, frames, tol, maxiter)
    variants = [
        ("fp", :fp, false),
        ("int64", :int64, false),
        ("int32-carry", :int32, false),
        ("int32-reconvert", :int32, true),
        ("int16-carry", :int16, false),
    ]
    out = Dict(v[1] => (iters=Int[], time=Float64[], err=Float64[], res=Float64[],
                       rescales=Int[], roundings=Int[]) for v in variants)
    for frame in 0:frames-1
        a = coefficient_field(N, kind, frame)
        fx, fy, fz = face_fields(a)
        b = apply_A(exact_solution(N, frame), fx, fy, fz)
        apply = v -> apply_A(v, fx, fy, fz)
        xref, _, _ = cg(b, apply, identity, zeros(N, N, N), 1e-10, 5000)
        nref = norm(xref)
        for (name, mode, reconv) in variants
            w = make_wmg(a; nu=2, int_mode=mode, reconvert=reconv)
            t0 = time_ns()
            x, it, rel = fgmres(b, apply, r -> wmg_precond(r, w), zeros(N, N, N), tol, maxiter, 30)
            dt = (time_ns() - t0) / 1e9
            push!(out[name].iters, it)
            push!(out[name].time, dt)
            push!(out[name].err, norm(x .- xref) / nref)
            push!(out[name].res, rel)
            push!(out[name].rescales, w.rescales[])
            push!(out[name].roundings, w.roundings[])
        end
    end
    return out
end

function main()
    Ns = [16]
    kind = "const"
    frames, tol, maxiter = 5, 1e-6, 300
    i = 1
    while i <= length(ARGS)
        key = ARGS[i]
        if key == "--N"
            i += 1
            Ns = Int[]
            while i <= length(ARGS) && !startswith(ARGS[i], "--")
                push!(Ns, parse(Int, ARGS[i])); i += 1
            end
        elseif key == "--coeff"
            kind = ARGS[i+1]; i += 2
        elseif key == "--frames"
            frames = parse(Int, ARGS[i+1]); i += 2
        elseif key == "--tol"
            tol = parse(Float64, ARGS[i+1]); i += 2
        elseif key == "--maxiter"
            maxiter = parse(Int, ARGS[i+1]); i += 2
        else
            error("unknown argument $key")
        end
    end
    for N in Ns
        out = run_int(N, kind, frames, tol, maxiter)
        println("\n== N=$N coeff=$kind tol=$tol frames=$frames (FGMRES(30))")
        println("| variant | iters mean | iters max | time mean | rel err mean | rel err max | final res max | rescales | roundings |")
        println("|---|---|---|---|---|---|---|---|---|")
        for name in ("fp", "int64", "int32-carry", "int32-reconvert", "int16-carry")
            d = out[name]
            println("| $name | $(round(sum(d.iters)/length(d.iters), digits=1)) | $(maximum(d.iters)) | " *
                    "$(round(sum(d.time)/length(d.time)*1e3, digits=1)) ms | " *
                    "$(round(sum(d.err)/length(d.err), sigdigits=3)) | $(round(maximum(d.err), sigdigits=3)) | " *
                    "$(round(maximum(d.res), sigdigits=3)) | $(sum(d.rescales)) | $(sum(d.roundings)) |")
        end
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
