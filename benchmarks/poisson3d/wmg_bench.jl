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

function level_energy(N, level, J, pos=:interior)
    s = level == J ? 2^J : 2^(level + 1)
    start = pos == :low ? 0 : pos == :high ? N - s : ((N ÷ s) ÷ 2) * s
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
    E = [level_energy(N, ℓ, J, p) for ℓ in 0:J, p in (:interior, :low, :high)]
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
        posi = sti == 0 ? 2 : sti + si == N ? 3 : 1
        posj = stj == 0 ? 2 : stj + sj == N ? 3 : 1
        posk = stk == 0 ? 2 : stk + sk == N ? 3 : 1
        d[k+1, j+1, i+1] = avg * (E[ℓi+1, posi] + E[ℓj+1, posj] + E[ℓk+1, posk])
    end
    return max.(d, 1e-12)
end

# --------------------------------------------------------------------------
# WMG V-cycle
# --------------------------------------------------------------------------
# Explicit coarse operator A_J = 2^{-3J} H (U^T A U) H^T. U^T A U is assembled
# from the face coefficients: along each direction the internal faces cancel
# and only the two boundary faces of a coarse block remain (plus the negative
# coupling across the shared face), summed over the transverse patch.
function assemble_coarse(N, J, K, fx, fy, fz)
    s = 1 << J
    n = K^3
    ix(k, j, i) = (k * K + j) * K + i + 1
    B = zeros(n, n)
    for k in 0:K-1, j in 0:K-1, p in 0:K-1
        kl = k*s+1:k*s+s
        jl = j*s+1:j*s+s
        left = sum(fx[kl, jl, p*s+1])
        right = sum(fx[kl, jl, (p+1)*s+1])
        a = ix(k, j, p)
        B[a, a] += left + right
        if p + 1 < K
            b = ix(k, j, p+1)
            B[a, b] -= right
            B[b, a] -= right
        end
    end
    for k in 0:K-1, p in 0:K-1, j in 0:K-1
        kl = k*s+1:k*s+s
        il = j*s+1:j*s+s
        left = sum(fy[kl, p*s+1, il])
        right = sum(fy[kl, (p+1)*s+1, il])
        a = ix(k, p, j)
        B[a, a] += left + right
        if p + 1 < K
            b = ix(k, p+1, j)
            B[a, b] -= right
            B[b, a] -= right
        end
    end
    for p in 0:K-1, j in 0:K-1, i in 0:K-1
        jl = j*s+1:j*s+s
        il = i*s+1:i*s+s
        left = sum(fz[p*s+1, jl, il])
        right = sum(fz[(p+1)*s+1, jl, il])
        a = ix(p, j, i)
        B[a, a] += left + right
        if p + 1 < K
            b = ix(p+1, j, i)
            B[a, b] -= right
            B[b, a] -= right
        end
    end
    # The coarse block holds V_J scaling coefficients (the transform stops at
    # level J), so there is no further transform inside it: A_J = 2^{-3J} B.
    return (2.0^(-3J)) .* B
end

function make_wmg(a; nu=2, omega=0.35, int_mode=:fp, reconvert=false, joffset=0, omega_scale=1.0)
    N = size(a, 1)
    J = max(1, round(Int, log2(N)) - 2 - joffset)
    K = N >> J
    fx, fy, fz = face_fields(a)
    A = v -> apply_A(v, fx, fy, fz)
    Ahat = v -> haar3!(A(haar3!(copy(v); inverse=true, levels=J)); levels=J)
    diag = diagonal_hat(a, N, J)
    Ac = assemble_coarse(N, J, K, fx, fy, fz)
    luA = lu(Ac)
    levels = [coarse_faces(fx, fy, fz, ℓ, N) for ℓ in 0:J]
    qmax = int_mode === :int16 ? Float64(2^15 - 1) :
           int_mode === :int32 ? Float64(2^31 - 1) :
           int_mode === :int64 ? Float64(2^62) : 0.0
    w = (N=N, J=J, K=K, A=A, Ahat=Ahat, diag=diag, nu=nu, omega=omega, Acoarse=Ac, luA=luA,
         levels=levels, int_mode=int_mode, int_scale=Ref(0.0), rescales=Ref(0),
         qmax=qmax, roundings=Ref(0), reconvert=reconvert, omegas=fill(omega, J + 1))
    if omega == :auto
        omegas = [omega_scale * 2 / (3 * estimate_lmax(w, ℓ)) for ℓ in 0:J]
        w = merge(w, (omegas=omegas,))
    end
    return w
end

# Power iteration on D^{-1} A_j restricted to the detail subspace (the only
# part the smoother touches), to bound the smoothing eigenvalue.
function mask_details!(x, half)
    for k in axes(x, 1), j in axes(x, 2), i in axes(x, 3)
        if !(i > half || j > half || k > half)
            x[i, j, k] = 0.0
        end
    end
    return x
end

function estimate_lmax(w, ℓ; iters=8)
    M = w.N >> ℓ
    half = M >> 1
    d = w.diag[1:M, 1:M, 1:M]
    x = mask_details!(randn(M, M, M), half)
    x ./= norm(x)
    for _ in 1:iters
        y = mask_details!(apply_level(w, ℓ, x) ./ d, half)
        x = y ./ norm(y)
    end
    y = mask_details!(apply_level(w, ℓ, x) ./ d, half)
    return dot(x, y)
end

# Patch-summed face coefficients at scale s = 2^level: the coarse face value is
# the sum of the s x s fine faces across it.
function coarse_faces(fx, fy, fz, ℓ, N)
    s = 1 << ℓ
    M = N >> ℓ
    sx = dropdims(sum(sum(reshape(fx, s, M, s, M, N + 1), dims=1), dims=3), dims=(1, 3))
    Fx = sx[:, :, 1:s:N+1]
    sy = dropdims(sum(sum(reshape(fy, s, M, N + 1, s, M), dims=1), dims=4), dims=(1, 4))
    Fy = sy[:, 1:s:N+1, :]
    sz = dropdims(sum(sum(reshape(fz, N + 1, s, M, s, M), dims=2), dims=4), dims=(2, 4))
    Fz = sz[1:s:N+1, :, :]
    return (Fx=Fx, Fy=Fy, Fz=Fz)
end

function apply_coarse_op(b, Fx, Fy, Fz, M)
    out = (Fx[:, :, 1:M] .+ Fx[:, :, 2:M+1] .+
           Fy[:, 1:M, :] .+ Fy[:, 2:M+1, :] .+
           Fz[1:M, :, :] .+ Fz[2:M+1, :, :]) .* b
    out[:, :, 2:M] .-= Fx[:, :, 2:M] .* b[:, :, 1:M-1]
    out[:, :, 1:M-1] .-= Fx[:, :, 2:M] .* b[:, :, 2:M]
    out[:, 2:M, :] .-= Fy[:, 2:M, :] .* b[:, 1:M-1, :]
    out[:, 1:M-1, :] .-= Fy[:, 2:M, :] .* b[:, 2:M, :]
    out[2:M, :, :] .-= Fz[2:M, :, :] .* b[1:M-1, :, :]
    out[1:M-1, :, :] .-= Fz[2:M, :, :] .* b[2:M, :, :]
    return out
end

# A_j = s^{-3} H_0 B_j H_0^{-1}: H_0 is the transform inside the M-block and
# B_j is the 7-point operator with patch-summed faces, applied in O(M^3).
function apply_level(w, ℓ, v)
    M = w.N >> ℓ
    lev = w.levels[ℓ+1]
    b = haar3!(copy(v); inverse=true, levels=w.J - ℓ)
    t = apply_coarse_op(b, lev.Fx, lev.Fy, lev.Fz, M) .* (2.0^(-3ℓ))
    return haar3!(t; levels=w.J - ℓ)
end

function smooth_details!(u, rhs, ℓ, w, nu)
    M = w.N >> ℓ
    half = M >> 1
    om = w.omegas[ℓ+1]
    for _ in 1:nu
        Au = apply_level(w, ℓ, u)
        @inbounds for k in 1:M, j in 1:M, i in 1:M
            if i > half || j > half || k > half
                u[i, j, k] += om * (rhs[i, j, k] - Au[i, j, k]) / w.diag[i, j, k]
            end
        end
        # Fixed-point carry-over of the smoothed state at the finest level.
        if w.int_mode != :fp && ℓ == 0
            m = maximum(abs, u)
            s = w.int_scale[]
            if s == 0.0 || m > s * w.qmax
                s = m / w.qmax
                w.int_scale[] = s
                w.rescales[] += 1
            end
            q = clamp.(round.(Int, u ./ s), -Int(w.qmax), Int(w.qmax))
            u .= q .* s
            w.roundings[] += 1
        end
    end
end

function vcycle!(u, rhs, ℓ, w)
    M = w.N >> ℓ
    if M <= w.K
        u .= reshape(w.luA \ vec(rhs), M, M, M)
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
    w.int_mode != :fp && w.reconvert && (w.int_scale[] = 0.0)
    rhs = haar3!(copy(r); levels=w.J)
    u = zeros(w.N, w.N, w.N)
    vcycle!(u, rhs, 0, w)
    return haar3!(u; inverse=true, levels=w.J)
end

# --------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------
function run_wmg(N, kind, frames, tol, maxiter; nu=2, omega=0.5)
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
        w = make_wmg(a; nu=nu, omega=omega)
        for (name, pre) in (("cg", identity), ("pcg", r -> invd .* r), ("wmg", r -> wmg_precond(r, w)))
            x0 = zeros(N, N, N)
            x, it, _ = name == "wmg" ? cg_safe(b, apply, pre, x0, tol, maxiter, w) : cg(b, apply, pre, x0, tol, maxiter)
            push!(rows[name * "_zero"], it)
            if prev[name] !== nothing
                tmin = Inf
                itw = 0
                for _ in 1:3
                    t0 = time_ns()
                    _, itw, _ = name == "wmg" ? cg_safe(b, apply, pre, prev[name], tol, maxiter, w) : cg(b, apply, pre, prev[name], tol, maxiter)
                    tmin = min(tmin, (time_ns() - t0) / 1e9)
                end
                push!(rows[name * "_warm"], itw)
                name == "wmg" && push!(rows["wmg_time"], tmin)
            end
            prev[name] = x
        end
    end
    return rows
end

function main()
    Ns = [8, 16]
    kind = "const"
    frames, tol, maxiter, nu, omega = 30, 1e-6, 1000, 2, 0.5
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
        elseif key == "--nu"
            nu = parse(Int, ARGS[i+1]); i += 2
        elseif key == "--omega"
            v = ARGS[i+1]; omega = v == "auto" ? :auto : parse(Float64, v); i += 2
        else
            error("unknown argument $key")
        end
    end
    for N in Ns
        rows = run_wmg(N, kind, frames, tol, maxiter; nu=nu, omega=omega)
        println("\n== N=$N coeff=$kind tol=$tol frames=$frames nu=$nu omega=$omega")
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
# CG with a safeguard for an indefinite WMG preconditioner: when r.z <= 0 the
# smoothing weights are reduced and the search direction is restarted.
function cg_safe(b, apply, pre, x0, tol, maxiter, w)
    x = copy(x0)
    r = b .- apply(x)
    z = pre(r)
    p = copy(z)
    rz = dot(r, z)
    negs = 0
    for it in 1:maxiter
        ap = apply(p)
        alpha = rz / dot(p, ap)
        x .+= alpha .* p
        r .-= alpha .* ap
        norm(r) / norm(b) < tol && return x, it, negs
        z = pre(r)
        rznew = dot(r, z)
        if rznew <= 0
            negs += 1
            w.omegas .= w.omegas .* 0.7
            z = pre(r)
            rznew = dot(r, z)
            p = copy(z)
            rz = rznew
        else
            p = z .+ (rznew / rz) .* p
            rz = rznew
        end
    end
    return x, maxiter, negs
end
