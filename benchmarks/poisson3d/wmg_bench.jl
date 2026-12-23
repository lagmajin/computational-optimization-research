# WMG-PCG on the common 3D pressure-Poisson input.
#
# Wavelet multigrid (Haar MRA) preconditioner in coefficient space:
#   A_hat  = W A W^T
#   level j: active block of size M = N >> j, coarse space = top-left (M/2)^3
#   V-cycle: damped-Jacobi smoothing on the detail coefficients of that level,
#            residual restricted to the coarse block, coarse correction added.
# The level operator is A_j = P^T A_hat P (P = embedding), so its diagonal is
# exactly diag(A_hat) on the block. diag(A_hat) is approximated by
#   d_q ~ (average of a over the support of psi_q) * sum_d E(level_d)
# where E(level) is the 1D Dirichlet energy of the Haar function, so the
# diagonal is exact for a = 1 up to boundary effects.
#
# Run:
#   julia wmg_bench.jl --N 8 16 --frames 30

include("common_bench.jl")

using Statistics

# --------------------------------------------------------------------------
# Orthogonal Haar transform in 3D (standard, non-periodic layout)
# --------------------------------------------------------------------------
function haar1d!(v; levels)
    n = length(v)
    tmp = similar(v)
    m = n
    for _ in 1:levels
        h = m >> 1
        @inbounds for i in 1:h
            a = v[2i-1]
            b = v[2i]
            tmp[i] = (a + b) / sqrt(2)
            tmp[h+i] = (a - b) / sqrt(2)
        end
        v[1:m] .= tmp[1:m]
        m = h
    end
    return v
end

function ihaar1d!(v; levels)
    n = length(v)
    tmp = similar(v)
    m = 2 * (n >> levels)
    while m <= n
        h = m >> 1
        @inbounds for i in 1:h
            c = v[i]
            d = v[h+i]
            tmp[2i-1] = (c + d) / sqrt(2)
            tmp[2i] = (c - d) / sqrt(2)
        end
        v[1:m] .= tmp[1:m]
        m <<= 1
    end
    return v
end

const PERMS = ((1, 2, 3), (2, 1, 3), (3, 2, 1))

function haar3!(u; inverse=false, levels)
    for dim in 1:3
        if dim != 1
            u = permutedims(u, PERMS[dim])
        end
        n = size(u, 1)
        rest = size(u, 2) * size(u, 3)
        m = reshape(u, n, rest)
        for j in 1:rest
            inverse ? ihaar1d!(view(m, :, j); levels) : haar1d!(view(m, :, j); levels)
        end
        if dim != 1
            u = permutedims(u, PERMS[dim])
        end
    end
    return u
end

# --------------------------------------------------------------------------
# Diagonal approximation
# --------------------------------------------------------------------------
function coord_level(r0, N, J)
    r0 < (N >> J) && return J
    return round(Int, log2(N)) - 1 - floor(Int, log2(r0))
end

function level_energy(N, level, J)
    s = level == J ? 2^J : 2^(level + 1)
    nblocks = N ÷ s
    start = (nblocks ÷ 2) * s
    psi = zeros(N)
    m = 1 / sqrt(s)
    if level == J
        psi[start+1:start+s] .= m
    else
        h = s >> 1
        psi[start+1:start+h] .= m
        psi[start+h+1:start+s] .-= m
    end
    e = 0.0
    for i in 1:N
        left = i > 1 ? psi[i-1] : 0.0
        right = i < N ? psi[i+1] : 0.0
        e += psi[i] * (2 * psi[i] - left - right)
    end
    return e
end

function diagonal_hat(a, N, J)
    E = [level_energy(N, ℓ, J) for ℓ in 0:J]
    P = zeros(N + 1, N + 1, N + 1)
    P[2:end, 2:end, 2:end] .= cumsum(cumsum(cumsum(a, dims=1), dims=2), dims=3)
    box(i0, i1, j0, j1, k0, k1) =
        P[i1+1, j1+1, k1+1] - P[i0+1, j1+1, k1+1] - P[i1+1, j0+1, k1+1] - P[i1+1, j1+1, k0+1] +
        P[i0+1, j0+1, k1+1] + P[i0+1, j1+1, k0+1] + P[i1+1, j0+1, k0+1] - P[i0+1, j0+1, k0+1]
    d = zeros(N, N, N)
    for k in 0:N-1, j in 0:N-1, i in 0:N-1
        ℓi = coord_level(i, N, J)
        ℓj = coord_level(j, N, J)
        ℓk = coord_level(k, N, J)
        si = ℓi == J ? 2^J : 2^(ℓi + 1)
        sj = ℓj == J ? 2^J : 2^(ℓj + 1)
        sk = ℓk == J ? 2^J : 2^(ℓk + 1)
        sti = ℓi == J ? i * 2^J : (i - (N >> (ℓi + 1))) * 2^(ℓi + 1)
        stj = ℓj == J ? j * 2^J : (j - (N >> (ℓj + 1))) * 2^(ℓj + 1)
        stk = ℓk == J ? k * 2^J : (k - (N >> (ℓk + 1))) * 2^(ℓk + 1)
        avg = box(sti, sti + si, stj, stj + sj, stk, stk + sk) / (si * sj * sk)
        d[k+1, j+1, i+1] = avg * (E[ℓi+1] + E[ℓj+1] + E[ℓk+1])
    end
    return max.(d, 1e-12)
end

# --------------------------------------------------------------------------
# WMG V-cycle
# --------------------------------------------------------------------------
function make_wmg(a; nu=2, omega=2 / 3)
    N = size(a, 1)
    J = max(1, round(Int, log2(N)) - 2)
    K = N >> J
    fx, fy, fz = face_fields(a)
    A = v -> apply_A(v, fx, fy, fz)
    Ahat = v -> haar3!(A(haar3!(copy(v); inverse=true, levels=J)); levels=J)
    diag = diagonal_hat(a, N, J)
    return (N=N, J=J, K=K, Ahat=Ahat, diag=diag, nu=nu, omega=omega)
end

function apply_level(w, ℓ, v)
    M = w.N >> ℓ
    full = zeros(w.N, w.N, w.N)
    full[1:M, 1:M, 1:M] .= v
    res = w.Ahat(full)
    return res[1:M, 1:M, 1:M]
end

function smooth_details!(u, rhs, ℓ, w, nu)
    M = w.N >> ℓ
    half = M >> 1
    for _ in 1:nu
        Au = apply_level(w, ℓ, u)
        @inbounds for k in 1:M, j in 1:M, i in 1:M
            if i > half || j > half || k > half
                u[i, j, k] += w.omega * (rhs[i, j, k] - Au[i, j, k]) / w.diag[i, j, k]
            end
        end
    end
end

function vcycle!(u, rhs, ℓ, w)
    M = w.N >> ℓ
    if M <= w.K
        for _ in 1:60
            Au = apply_level(w, ℓ, u)
            @inbounds for k in 1:M, j in 1:M, i in 1:M
                u[i, j, k] += w.omega * (rhs[i, j, k] - Au[i, j, k]) / w.diag[i, j, k]
            end
        end
        return
    end
    half = M >> 1
    smooth_details!(u, rhs, ℓ, w, w.nu)
    r = rhs .- apply_level(w, ℓ, u)
    ec = zeros(half, half, half)
    vcycle!(ec, r[1:half, 1:half, 1:half], ℓ + 1, w)
    u[1:half, 1:half, 1:half] .+= ec
    smooth_details!(u, rhs, ℓ, w, w.nu)
end

function wmg_precond(r, w)
    rhs = haar3!(copy(r); levels=w.J)
    u = zeros(w.N, w.N, w.N)
    vcycle!(u, rhs, 0, w)
    return haar3!(u; inverse=true, levels=w.J)
end

# --------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------
function run_wmg(N, kind, frames, tol, maxiter)
    rows = Dict("cg_zero" => Int[], "cg_warm" => Int[],
                "pcg_zero" => Int[], "pcg_warm" => Int[],
                "wmg_zero" => Int[], "wmg_warm" => Int[],
                "wmg_time" => Float64[])
    prev = Dict{String, Union{Nothing, Array{Float64, 3}}}("cg" => nothing, "pcg" => nothing, "wmg" => nothing)
    for frame in 0:frames-1
        a = coefficient_field(N, kind, frame)
        fx, fy, fz = face_fields(a)
        b = apply_A(exact_solution(N, frame), fx, fy, fz)
        apply = v -> apply_A(v, fx, fy, fz)
        invd = 1.0 ./ diagonal(fx, fy, fz)
        w = make_wmg(a; nu=2)
        for (name, pre) in (("cg", identity), ("pcg", r -> invd .* r), ("wmg", r -> wmg_precond(r, w)))
            x0 = zeros(N, N, N)
            x, it, _ = cg(b, apply, pre, x0, tol, maxiter)
            push!(rows[name * "_zero"], it)
            if prev[name] !== nothing
                t0 = time_ns()
                _, itw, _ = cg(b, apply, pre, prev[name], tol, maxiter)
                push!(rows[name * "_warm"], itw)
                name == "wmg" && push!(rows["wmg_time"], (time_ns() - t0) / 1e9)
            end
            prev[name] = x
        end
    end
    return rows
end

function main()
    Ns = [8, 16]
    kind = "const"
    frames, tol, maxiter = 30, 1e-6, 1000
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
        rows = run_wmg(N, kind, frames, tol, maxiter)
        println("\n== N=$N coeff=$kind tol=$tol frames=$frames")
        println("| method | init | mean | median | max | total |")
        println("|---|---|---|---|---|---|")
        for m in ("cg", "pcg", "wmg"), lab in ("zero", "warm")
            v = rows[m * "_" * lab]
            isempty(v) && continue
            println("| $m | $lab | $(round(mean(v), digits=1)) | $(round(median(v), digits=1)) | $(maximum(v)) | $(sum(v)) |")
        end
        t = rows["wmg_time"]
        isempty(t) || println("| wmg time | warm | $(round(mean(t)*1e3, digits=2)) ms | $(round(median(t)*1e3, digits=2)) ms | $(round(maximum(t)*1e3, digits=2)) ms | |")
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
