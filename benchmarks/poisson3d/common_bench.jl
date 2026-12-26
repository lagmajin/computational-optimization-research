# Common 3D pressure-Poisson benchmark (Julia version).
#
# Same spec and conventions as common_bench.py (see README.md):
#   unit cube, homogeneous Dirichlet, N^3 interior points,
#   A = -div(a grad) with the symmetric 7-point stencil, h = 1/(N+1),
#   convergence on the independently recomputed FP64 residual.
#
# Run:
#   julia common_bench.jl --N 16 32 --coeff const var --frames 30 --repeats 3

using LinearAlgebra
using Statistics

# --------------------------------------------------------------------------
# Problem construction
# --------------------------------------------------------------------------
function face_fields(a)
    n = size(a, 1)
    fx = Array{Float64}(undef, n, n, n + 1)
    fx[:, :, 1] .= a[:, :, 1]
    fx[:, :, n + 1] .= a[:, :, n]
    fx[:, :, 2:n] .= 0.5 .* (a[:, :, 1:n-1] .+ a[:, :, 2:n])
    fy = Array{Float64}(undef, n, n + 1, n)
    fy[:, 1, :] .= a[:, 1, :]
    fy[:, n + 1, :] .= a[:, n, :]
    fy[:, 2:n, :] .= 0.5 .* (a[:, 1:n-1, :] .+ a[:, 2:n, :])
    fz = Array{Float64}(undef, n + 1, n, n)
    fz[1, :, :] .= a[1, :, :]
    fz[n + 1, :, :] .= a[n, :, :]
    fz[2:n, :, :] .= 0.5 .* (a[1:n-1, :, :] .+ a[2:n, :, :])
    return fx, fy, fz
end

function diagonal(fx, fy, fz)
    return fx[:, :, 1:end-1] .+ fx[:, :, 2:end] .+
           fy[:, 1:end-1, :] .+ fy[:, 2:end, :] .+
           fz[1:end-1, :, :] .+ fz[2:end, :, :]
end

# Single-pass 7-point stencil: broadcast chains over the face arrays were
# 2-3x slower and allocated temporaries on every call.
# Loop order is i,j,k (k innermost) so the first/contiguous Julia dimension (k=z)
# is traversed sequentially; the old k,j,i order strided the contiguous dim.
function apply_7pt!(out, u, Fx, Fy, Fz, M)
    @inbounds for i in 1:M, j in 1:M, k in 1:M
        s = (Fx[k, j, i] + Fx[k, j, i+1] + Fy[k, j, i] + Fy[k, j+1, i] +
             Fz[k, j, i] + Fz[k+1, j, i]) * u[k, j, i]
        i > 1 && (s -= Fx[k, j, i] * u[k, j, i-1])
        i < M && (s -= Fx[k, j, i+1] * u[k, j, i+1])
        j > 1 && (s -= Fy[k, j, i] * u[k, j-1, i])
        j < M && (s -= Fy[k, j+1, i] * u[k, j+1, i])
        k > 1 && (s -= Fz[k, j, i] * u[k-1, j, i])
        k < M && (s -= Fz[k+1, j, i] * u[k+1, j, i])
        out[k, j, i] = s
    end
    return out
end

function apply_7pt(u, Fx, Fy, Fz, M)
    return apply_7pt!(similar(u), u, Fx, Fy, Fz, M)
end

function apply_A!(out, u, fx, fy, fz)
    return apply_7pt!(out, u, fx, fy, fz, size(u, 1))
end

function apply_A(u, fx, fy, fz)
    return apply_7pt(u, fx, fy, fz, size(u, 1))
end

function coefficient_field(n, kind, frame)
    h = 1.0 / (n + 1)
    c = ((1:n) .- 0.5) .* h
    x = reshape(c, 1, 1, n)
    y = reshape(c, 1, n, 1)
    z = reshape(c, n, 1, 1)
    kind == "const" && return ones(n, n, n)
    ph = 0.10 * frame
    a = 1.0 .+ 0.7 .* sin.(2π .* (x .+ ph)) .* cos.(2π .* y) .* sin.(2π .* (z .- 0.05 * frame))
    return max.(a, 0.05)
end

function exact_solution(n, frame)
    h = 1.0 / (n + 1)
    c = ((1:n) .- 0.5) .* h
    x = reshape(c, 1, 1, n)
    y = reshape(c, 1, n, 1)
    z = reshape(c, n, 1, 1)
    ph = 0.04 * frame
    u = sin.(π .* x) .* sin.(π .* y) .* sin.(π .* z) .* (1.0 .+ 0.3 .* sin.(2π .* (x .+ ph)))
    if frame == 15
        u = u .+ 0.8 .* exp.(-(((x .- 0.5) .^ 2 .+ (y .- 0.5) .^ 2 .+ (z .- 0.5) .^ 2) ./ 0.01))
    end
    return u
end

# --------------------------------------------------------------------------
# Solvers
# --------------------------------------------------------------------------
function cg(b, apply, precond, x0, tol, maxiter)
    x = copy(x0)
    r = b .- apply(x)
    nb = norm(b)
    true_rel = norm(r) / nb
    true_rel <= tol && return x, 0, true_rel
    z = precond(r)
    p = copy(z)
    rz = dot(r, z)
    for it in 1:maxiter
        ap = apply(p)
        alpha = rz / dot(p, ap)
        x .+= alpha .* p
        r .-= alpha .* ap
        true_rel = norm(b .- apply(x)) / nb
        true_rel <= tol && return x, it, true_rel
        z = precond(r)
        rz_new = dot(r, z)
        p = z .+ (rz_new / rz) .* p
        rz = rz_new
    end
    return x, maxiter, true_rel
end

function solve_frame(fx, fy, fz, b, method, x0, tol, maxiter)
    apply = v -> apply_A(v, fx, fy, fz)
    if method == "cg"
        return cg(b, apply, identity, x0, tol, maxiter)
    elseif method == "pcg-jacobi"
        inv = 1.0 ./ diagonal(fx, fy, fz)
        return cg(b, apply, r -> inv .* r, x0, tol, maxiter)
    end
    error("unknown method $method")
end

# --------------------------------------------------------------------------
# Frame series
# --------------------------------------------------------------------------
function run_series(n, coeff_kind, frames, tol, maxiter, repeats)
    methods = ("cg", "pcg-jacobi")
    stats = Dict(m => Dict("zero" => Int[], "warm" => Int[],
                           "times_zero" => Float64[], "times_warm" => Float64[])
                 for m in methods)
    prev = Dict{String, Union{Nothing, Array{Float64, 3}}}(m => nothing for m in methods)
    for frame in 0:frames-1
        a = coefficient_field(n, coeff_kind, frame)
        fx, fy, fz = face_fields(a)
        xt = exact_solution(n, frame)
        b = apply_A(xt, fx, fy, fz)
        for m in methods
            x_zero = nothing
            for label in ("zero", "warm")
                label == "warm" && prev[m] === nothing && continue
                x0 = label == "zero" ? zeros(size(b)) : prev[m]
                best = nothing
                for _ in 1:(n <= 32 ? repeats : 1)
                    t0 = time_ns()
                    x, it, rel = solve_frame(fx, fy, fz, b, m, x0, tol, maxiter)
                    dt = (time_ns() - t0) / 1e9
                    if best === nothing || dt < best[3]
                        best = (x, it, dt, rel)
                    end
                end
                push!(stats[m][label], best[2])
                push!(stats[m]["times_" * label], best[3])
                label == "zero" && (x_zero = best[1])
            end
            prev[m] = x_zero
        end
    end
    return stats
end

function summarize(v)
    s = Float64.(v)
    return (mean=sum(s) / length(s), median=median(s), max=maximum(s), total=sum(s))
end

function main()
    Ns = [16, 32]
    kinds = ["const", "var"]
    frames, tol, maxiter, repeats = 30, 1e-6, 1000, 3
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
            i += 1
            kinds = String[]
            while i <= length(ARGS) && !startswith(ARGS[i], "--")
                push!(kinds, ARGS[i]); i += 1
            end
        elseif key == "--frames"
            frames = parse(Int, ARGS[i+1]); i += 2
        elseif key == "--tol"
            tol = parse(Float64, ARGS[i+1]); i += 2
        elseif key == "--maxiter"
            maxiter = parse(Int, ARGS[i+1]); i += 2
        elseif key == "--repeats"
            repeats = parse(Int, ARGS[i+1]); i += 2
        else
            error("unknown argument $key")
        end
    end

    for n in Ns, kind in kinds
        stats = run_series(n, kind, frames, tol, maxiter, repeats)
        println("\n== N=$n coeff=$kind tol=$tol frames=$frames repeats=$repeats")
        println("| method | init | mean | median | max | total |")
        println("|---|---|---|---|---|---|")
        for m in ("cg", "pcg-jacobi"), label in ("zero", "warm")
            s = summarize(stats[m][label])
            println("| $m | $label | $(round(s.mean, digits=1)) | $(round(s.median, digits=1)) | $(s.max) | $(s.total) |")
        end
        for m in ("cg", "pcg-jacobi"), label in ("zero", "warm")
            t = summarize(stats[m]["times_" * label])
            println("| $m time | $label | $(round(t.mean*1e3, digits=2)) ms | $(round(t.median*1e3, digits=2)) ms | $(round(t.max*1e3, digits=2)) ms | |")
        end
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
