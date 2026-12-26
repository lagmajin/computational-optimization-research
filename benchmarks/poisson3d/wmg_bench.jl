# WMG-PCG on the common 3D pressure-Poisson input.
#
# Wavelet multigrid (Haar MRA) preconditioner in coefficient space:
#   A_hat  = W A W^T
#   level j: active block of size M = N >> j, coarse space = top-left (M/2)^3
#   V-cycle: damped-Jacobi smoothing on the detail coefficients of that level,
#            residual restricted to the coarse block, coarse correction added.
# The level operator is A_j = P^T A_hat P (P = embedding), so its diagonal is
# exactly diag(A_hat) on the block. diag(A_hat) is built from patch sums of the
# face coefficients: a detail Haar function weights the middle face of its
# support by 4/s and the two support-boundary faces by 1/s, and the squared
# transverse Haar factors are 1/(s_y s_z) over their supports. Averaging a
# over the support instead underestimates mixed-scale supports by 2-3x
# (N=64 frame 8), which pushed lambda_max(D^{-1} A) above 2/omega and made the
# smoother unstable.
#
# Run:
#   julia wmg_bench.jl --N 8 16 --frames 30

include("common_bench.jl")

using Statistics
using SparseArrays

# --------------------------------------------------------------------------
# Orthogonal Haar transform in 3D (standard, non-periodic layout)
# --------------------------------------------------------------------------
const ISQRT2 = 1 / sqrt(2.0)

function haar1d!(v, tmp; levels, c)
    n = length(v)
    m = n
    for _ in 1:levels
        h = m >> 1
        @inbounds for i in 1:h
            a = v[2i-1]
            b = v[2i]
            tmp[i] = (a + b) * c
            tmp[h+i] = (a - b) * c
        end
        @inbounds for i in 1:m
            v[i] = tmp[i]
        end
        m = h
    end
    return v
end

function ihaar1d!(v, tmp; levels, c)
    n = length(v)
    m = 2 * (n >> levels)
    while m <= n
        h = m >> 1
        @inbounds for i in 1:h
            s = v[i]
            d = v[h+i]
            tmp[2i-1] = (s + d) * c
            tmp[2i] = (s - d) * c
        end
        @inbounds for i in 1:m
            v[i] = tmp[i]
        end
        m <<= 1
    end
    return v
end

# One tmp buffer per dimension: the old per-column `similar(v)` allocated
# ~4096 vectors per dimension. Sweeping the axes without restoring between
# dimensions cuts permutedims from 4 to 3.
function transform_columns!(u, inverse, levels)
    n = size(u, 1)
    rest = size(u, 2) * size(u, 3)
    m = reshape(u, n, rest)
    T = eltype(u)
    tmp = Vector{T}(undef, n)
    c = T(ISQRT2)
    for j in 1:rest
        v = view(m, :, j)
        inverse ? ihaar1d!(v, tmp; levels, c) : haar1d!(v, tmp; levels, c)
    end
end

# Blocked 3D permutes for the two stride-heavy cases in haar3!. At N>=128 the
# (3,2,1)/(2,3,1) permutedims! are cache-hostile (measured dominant Haar cost at
# N=256); tiling keeps source/destination blocks in cache. (2,1,3) is already a
# cheap plane-swap pattern, so it stays on Base permutedims!.
function _perm321_blocked!(dst::AbstractArray{T,3}, src::AbstractArray{T,3}) where T
    n1, n2, n3 = size(src)
    B = 16
    @inbounds for i in 1:B:n1
        imax = min(i + B - 1, n1)
        for j in 1:B:n2
            jmax = min(j + B - 1, n2)
            for k in 1:B:n3
                kmax = min(k + B - 1, n3)
                for kk in k:kmax, jj in j:jmax, ii in i:imax
                    dst[kk, jj, ii] = src[ii, jj, kk]
                end
            end
        end
    end
    return dst
end

function _perm231_blocked!(dst::AbstractArray{T,3}, src::AbstractArray{T,3}) where T
    n1, n2, n3 = size(src)
    B = 16
    @inbounds for i in 1:B:n1
        imax = min(i + B - 1, n1)
        for j in 1:B:n2
            jmax = min(j + B - 1, n2)
            for k in 1:B:n3
                kmax = min(k + B - 1, n3)
                for kk in k:kmax, jj in j:jmax, ii in i:imax
                    dst[jj, kk, ii] = src[ii, jj, kk]
                end
            end
        end
    end
    return dst
end

@inline function _perm321!(dst, src)
    if length(src) >= 128^3
        return _perm321_blocked!(dst, src)
    end
    return permutedims!(dst, src, (3, 2, 1))
end

@inline function _perm231!(dst, src)
    if length(src) >= 128^3
        return _perm231_blocked!(dst, src)
    end
    return permutedims!(dst, src, (2, 3, 1))
end

# Mutates u and scratch; returns the array holding the transform.
# levels == 0 is a no-op and returns u. Pass preallocated scratch (same
# size/type as u) on hot paths to avoid the 1-array/call alloc.
function haar3!(u; inverse=false, levels, scratch=similar(u))
    levels == 0 && return u
    transform_columns!(u, inverse, levels)
    permutedims!(scratch, u, (2, 1, 3))
    transform_columns!(scratch, inverse, levels)
    _perm321!(u, scratch)
    transform_columns!(u, inverse, levels)
    _perm231!(scratch, u)
    return scratch
end

# --------------------------------------------------------------------------
# Exact diagonal of A_hat (from face-coefficient patch sums)
# --------------------------------------------------------------------------
function coord_level(r0, N, J)
    r0 < (N >> J) && return J
    return round(Int, log2(N)) - 1 - floor(Int, log2(r0))
end

# Axes: array dim 1 = z (fz face), dim 2 = y (fy face), dim 3 = x (fx face).
# Per-coordinate levels/support/face indices are precomputed once; the old
# per-voxel coord_level/log2 calls dominated setup (50 ms at N=64, 638 ms at N=128).
function diagonal_hat(N, J, fx, fy, fz)
    T = eltype(fx)
    Px = zeros(T, N + 1, N + 1, N + 1)
    Px[2:end, 2:end, :] .= cumsum(cumsum(fx, dims=1), dims=2)
    Py = zeros(T, N + 1, N + 1, N + 1)
    Py[2:end, :, 2:end] .= cumsum(cumsum(fy, dims=1), dims=3)
    Pz = zeros(T, N + 1, N + 1, N + 1)
    Pz[:, 2:end, 2:end] .= cumsum(cumsum(fz, dims=2), dims=3)

    sv = Vector{Int}(undef, N)
    stv = Vector{Int}(undef, N)
    fL = Vector{Int}(undef, N)
    fC = Vector{Int}(undef, N)
    fR = Vector{Int}(undef, N)
    wi = Vector{T}(undef, N)
    wci = Vector{T}(undef, N)
    for r in 0:N-1
        idx = r + 1
        l = coord_level(r, N, J)
        s = l == J ? 2^J : 2^(l + 1)
        st = l == J ? r * 2^J : (r - (N >> (l + 1))) * 2^(l + 1)
        sv[idx] = s
        stv[idx] = st
        fL[idx] = st + 1
        fR[idx] = st + s + 1
        det = l != J
        fC[idx] = det ? st + (s >> 1) + 1 : st + 1
        wi[idx] = T(1.0) / s
        wci[idx] = det ? T(4.0) / s : zero(T)
    end

    d = zeros(T, N, N, N)
    # i=x(dim3), j=y(dim2), k=z(dim1, contiguous) — k must be innermost.
    @inbounds for i in 1:N, j in 1:N, k in 1:N
        sti = stv[i]; stj = stv[j]; stk = stv[k]
        si = sv[i]; sj = sv[j]; sk = sv[k]
        k1 = stk + sk + 1; k0 = stk + 1
        j1 = stj + sj + 1; j0 = stj + 1
        i1 = sti + si + 1; i0 = sti + 1

        f = fL[i]; fc = fC[i]
        sxL = Px[k1, j1, f] - Px[k0, j1, f] - Px[k1, j0, f] + Px[k0, j0, f]
        sxR = Px[k1, j1, fR[i]] - Px[k0, j1, fR[i]] - Px[k1, j0, fR[i]] + Px[k0, j0, fR[i]]
        sxC = Px[k1, j1, fc] - Px[k0, j1, fc] - Px[k1, j0, fc] + Px[k0, j0, fc]
        ex = ((sxL + sxR) * wi[i] + sxC * wci[i]) * (wi[j] * wi[k])

        f = fL[j]; fc = fC[j]
        syL = Py[k1, f, i1] - Py[k0, f, i1] - Py[k1, f, i0] + Py[k0, f, i0]
        syR = Py[k1, fR[j], i1] - Py[k0, fR[j], i1] - Py[k1, fR[j], i0] + Py[k0, fR[j], i0]
        syC = Py[k1, fc, i1] - Py[k0, fc, i1] - Py[k1, fc, i0] + Py[k0, fc, i0]
        ey = ((syL + syR) * wi[j] + syC * wci[j]) * (wi[i] * wi[k])

        f = fL[k]; fc = fC[k]
        szL = Pz[f, j1, i1] - Pz[f, j0, i1] - Pz[f, j1, i0] + Pz[f, j0, i0]
        szR = Pz[fR[k], j1, i1] - Pz[fR[k], j0, i1] - Pz[fR[k], j1, i0] + Pz[fR[k], j0, i0]
        szC = Pz[fc, j1, i1] - Pz[fc, j0, i1] - Pz[fc, j1, i0] + Pz[fc, j0, i0]
        ez = ((szL + szR) * wi[k] + szC * wci[k]) * (wi[i] * wi[j])

        d[k, j, i] = ez + ey + ex
    end
    return d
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
    ix(k, j, i) = (i * K + j) * K + k + 1
    diag = zeros(n)
    rows = Int[]
    cols = Int[]
    vals = Float64[]
    for k in 0:K-1, j in 0:K-1, p in 0:K-1
        kl = k*s+1:k*s+s
        jl = j*s+1:j*s+s
        left = sum(fx[kl, jl, p*s+1])
        right = sum(fx[kl, jl, (p+1)*s+1])
        a = ix(k, j, p)
        diag[a] += left + right
        if p + 1 < K
            b = ix(k, j, p+1)
            push!(rows, a); push!(cols, b); push!(vals, -right)
            push!(rows, b); push!(cols, a); push!(vals, -right)
        end
    end
    for k in 0:K-1, p in 0:K-1, j in 0:K-1
        kl = k*s+1:k*s+s
        il = j*s+1:j*s+s
        left = sum(fy[kl, p*s+1, il])
        right = sum(fy[kl, (p+1)*s+1, il])
        a = ix(k, p, j)
        diag[a] += left + right
        if p + 1 < K
            b = ix(k, p+1, j)
            push!(rows, a); push!(cols, b); push!(vals, -right)
            push!(rows, b); push!(cols, a); push!(vals, -right)
        end
    end
    for p in 0:K-1, j in 0:K-1, i in 0:K-1
        jl = j*s+1:j*s+s
        il = i*s+1:i*s+s
        left = sum(fz[p*s+1, jl, il])
        right = sum(fz[(p+1)*s+1, jl, il])
        a = ix(p, j, i)
        diag[a] += left + right
        if p + 1 < K
            b = ix(p+1, j, i)
            push!(rows, a); push!(cols, b); push!(vals, -right)
            push!(rows, b); push!(cols, a); push!(vals, -right)
        end
    end
    for a in 1:n
        push!(rows, a); push!(cols, a); push!(vals, diag[a])
    end
    # The coarse block holds V_J scaling coefficients (the transform stops at
    # level J), so there is no further transform inside it: A_J = 2^{-3J} B.
    return sparse(rows, cols, vals, n, n) * (2.0^(-3J))
end

function make_wmg(a; nu=2, omega=0.35, int_mode=:fp, reconvert=false, joffset=0,
                  omega_scale=1.0, real_type=Float64)
    N = size(a, 1)
    J = max(1, round(Int, log2(N)) - 2 - joffset)
    K = N >> J
    T = real_type
    fx64, fy64, fz64 = face_fields(a)
    if T === Float64
        fx, fy, fz = fx64, fy64, fz64
    else
        fx, fy, fz = T.(fx64), T.(fy64), T.(fz64)
    end
    A = v -> apply_A(v, fx, fy, fz)
    Ahat = v -> haar3!(A(haar3!(copy(v); inverse=true, levels=J)); levels=J)
    diag = diagonal_hat(N, J, fx, fy, fz)
    Ac = assemble_coarse(N, J, K, fx64, fy64, fz64)
    facA = cholesky(Ac)
    levels = [coarse_faces(fx, fy, fz, ℓ, N) for ℓ in 0:J]
    # Per-level work buffers (M^3, M=N>>ℓ): scratch for haar3!, and two work arrays
    # for in-place level_physical! / post-smooth stencil. ec/rc are allocated per
    # vcycle call (small, and avoids recursion aliasing with child-level b/t).
    scratch = [Array{T,3}(undef, N >> ℓ, N >> ℓ, N >> ℓ) for ℓ in 0:J]
    work_a = [Array{T,3}(undef, N >> ℓ, N >> ℓ, N >> ℓ) for ℓ in 0:J]
    work_b = [Array{T,3}(undef, N >> ℓ, N >> ℓ, N >> ℓ) for ℓ in 0:J]
    sol = zeros(T, N, N, N)
    qmax = int_mode === :int16 ? Float64(2^15 - 1) :
           int_mode === :int32 ? Float64(2^31 - 1) :
           int_mode === :int64 ? Float64(2^62) : 0.0
    om0 = omega === :auto ? zero(T) : T(omega)
    w = (N=N, J=J, K=K, A=A, Ahat=Ahat, diag=diag, nu=nu, omega=omega, Acoarse=Ac, facA=facA,
         levels=levels, scratch=scratch, work_a=work_a, work_b=work_b, sol=sol,
         int_mode=int_mode, int_scale=Ref(0.0), rescales=Ref(0),
         qmax=qmax, roundings=Ref(0), reconvert=reconvert, omegas=fill(om0, J + 1))
    if omega === :auto
        omegas = T.([omega_scale * 2 / (3 * estimate_lmax(w, ℓ)) for ℓ in 0:J])
        w = merge(w, (omegas=omegas,))
    end
    return w
end

# Power iteration on D^{-1} A_j restricted to the detail subspace (the only
# part the smoother touches), to bound the smoothing eigenvalue.
function mask_details!(x, half)
    @inbounds for i3 in axes(x, 3), i2 in axes(x, 2), i1 in axes(x, 1)
        if !(i1 > half || i2 > half || i3 > half)
            x[i1, i2, i3] = 0.0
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
    ℓ == 0 && return (Fx=fx, Fy=fy, Fz=fz)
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

# Single pass over the 7-point stencil (shared with apply_A in common_bench).
function apply_coarse_op(b, Fx, Fy, Fz, M)
    return apply_7pt(b, Fx, Fy, Fz, M)
end

# A_j = s^{-3} H_0 B_j H_0^{-1}: H_0 is the transform inside the M-block and
# B_j is the 7-point operator with patch-summed faces, applied at O(M^3).
function apply_level(w, ℓ, u)
    M = w.N >> ℓ
    lev = w.levels[ℓ+1]
    b = haar3!(copy(u); inverse=true, levels=w.J - ℓ)
    t = apply_coarse_op(b, lev.Fx, lev.Fy, lev.Fz, M) .* eltype(u)(2.0^(-3ℓ))
    return haar3!(t; levels=w.J - ℓ)
end

# In-place variant: writes A_j*u into dst, using b/t as scratch (all M^3, distinct).
function apply_level!(dst, w, ℓ, u, b, t)
    M = w.N >> ℓ
    lev = w.levels[ℓ+1]
    levels = w.J - ℓ
    copyto!(b, u)
    bphys = haar3!(b; inverse=true, levels=levels, scratch=t) # levels==0 -> b, else -> t
    apply_7pt!(dst, bphys, lev.Fx, lev.Fy, lev.Fz, M)
    s = eltype(u)(2.0^(-3ℓ))
    @inbounds @. dst = dst * s
    out = haar3!(dst; levels=levels, scratch=b) # levels==0 -> dst, else -> b
    if out !== dst
        copyto!(dst, out)
    end
    return dst
end

# Stage-1 low-pass along each axis of an M^3 array -> (M/2)^3.
function lowpass3(t)
    M = size(t, 1); half = M >> 1
    T = eltype(t)
    c = T(ISQRT2)
    L1 = Array{T}(undef, half, M, M)
    @inbounds for c2 in 1:M, b in 1:M, a in 1:half
        L1[a, b, c2] = (t[2a-1, b, c2] + t[2a, b, c2]) * c
    end
    L2 = Array{T}(undef, half, half, M)
    @inbounds for c2 in 1:M, b in 1:half, a in 1:half
        L2[a, b, c2] = (L1[a, 2b-1, c2] + L1[a, 2b, c2]) * c
    end
    L3 = Array{T}(undef, half, half, half)
    @inbounds for c2 in 1:half, b in 1:half, a in 1:half
        L3[a, b, c2] = (L2[a, b, 2c2-1] + L2[a, b, 2c2]) * c
    end
    return L3
end

# The coarse block [1:half]^3 of a levels-stage forward transform equals the
# stage-1 low-pass in each axis followed by the remaining levels-1 stages
# inside the half-size block (levels >= 1). Much cheaper than a full transform.
function coarse_block_forward(t, levels)
    C = lowpass3(t)
    return levels == 1 ? C : haar3!(C; levels=levels-1)
end

# Physical-space inverse transform of u and the physical A_ℓ u, both needed by
# the residual and reused by the first post-smoothing sweep.
function level_physical(w, ℓ, u)
    M = w.N >> ℓ
    lev = w.levels[ℓ+1]
    b = haar3!(copy(u); inverse=true, levels=w.J - ℓ)
    t = apply_coarse_op(b, lev.Fx, lev.Fy, lev.Fz, M) .* eltype(u)(2.0^(-3ℓ))
    return b, t
end

# In-place variant: fills b with physical-space inverse(u) and t with physical A_ℓ u.
# Uses `scratch` as the Haar scratch for levels>0. b and t must be distinct M^3 buffers.
function level_physical!(b, t, w, ℓ, u, scratch)
    M = w.N >> ℓ
    lev = w.levels[ℓ+1]
    levels = w.J - ℓ
    copyto!(b, u)
    bphys = haar3!(b; inverse=true, levels=levels, scratch=scratch) # levels==0 -> b, else -> scratch
    if bphys !== b
        copyto!(b, bphys)
    end
    apply_7pt!(t, b, lev.Fx, lev.Fy, lev.Fz, M)
    s = eltype(u)(2.0^(-3ℓ))
    @inbounds @. t = t * s
    return b, t
end

function smooth_details!(u, rhs, ℓ, w, nu; first_zero=false, Au_first=nothing)
    M = w.N >> ℓ
    half = M >> 1
    om = w.omegas[ℓ+1]
    for step in 1:nu
        if step == 1 && first_zero
            # u/diag/rhs are indexed [dim1, dim2, dim3]; dim1 is contiguous in Julia,
            # so dim1 index (i1) must be the innermost loop variable.
            @inbounds for i3 in 1:M, i2 in 1:M, i1 in 1:M
                if i1 > half || i2 > half || i3 > half
                    u[i1, i2, i3] = om * rhs[i1, i2, i3] / w.diag[i1, i2, i3]
                end
            end
        else
            if step == 1 && Au_first !== nothing
                Au = Au_first
            else
                Au = w.work_b[ℓ+1]
                apply_level!(Au, w, ℓ, u, w.work_a[ℓ+1], w.scratch[ℓ+1])
            end
            @inbounds for i3 in 1:M, i2 in 1:M, i1 in 1:M
                if i1 > half || i2 > half || i3 > half
                    u[i1, i2, i3] += om * (rhs[i1, i2, i3] - Au[i1, i2, i3]) / w.diag[i1, i2, i3]
                end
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
    T = eltype(rhs)
    if M <= w.K
        if T === Float64
            u .= reshape(w.facA \ vec(rhs), M, M, M)
        else
            u .= reshape(T.(w.facA \ Float64.(vec(rhs))), M, M, M)
        end
        return
    end
    half = M >> 1
    levels = w.J - ℓ
    smooth_details!(u, rhs, ℓ, w, w.nu; first_zero=true)
    b = w.work_a[ℓ+1]
    t = w.work_b[ℓ+1]
    level_physical!(b, t, w, ℓ, u, w.scratch[ℓ+1])
    rc = rhs[1:half, 1:half, 1:half] .- coarse_block_forward(t, levels)
    ec = zeros(T, half, half, half)
    vcycle!(ec, rc, ℓ + 1, w)
    u[1:half, 1:half, 1:half] .+= ec
    # physical(ec embedded) = upsample2(inverse transform of the half^3 block) * 2^{-3/2}
    cphys = if levels == 1
        ec
    else
        cbuf = w.scratch[ℓ+2]
        copyto!(cbuf, ec)
        haar3!(cbuf; inverse=true, levels=levels-1, scratch=w.work_b[ℓ+2])
    end
    scale = T(ISQRT2) * T(ISQRT2) * T(ISQRT2)
    @inbounds for i in 1:M, j in 1:M, k in 1:M
        b[k, j, i] += cphys[(k+1)>>1, (j+1)>>1, (i+1)>>1] * scale
    end
    lev = w.levels[ℓ+1]
    apply_7pt!(t, b, lev.Fx, lev.Fy, lev.Fz, M)
    s = T(2.0^(-3ℓ))
    @inbounds @. t = t * s
    Au = haar3!(t; levels=levels, scratch=w.scratch[ℓ+1])
    smooth_details!(u, rhs, ℓ, w, w.nu; Au_first=Au)
end

function wmg_precond(r, w)
    w.int_mode != :fp && w.reconvert && (w.int_scale[] = 0.0)
    T = eltype(w.diag)
    rin = eltype(r) === T ? copy(r) : T.(r)
    rhs = haar3!(rin; levels=w.J, scratch=w.scratch[1])
    # haar3! returns scratch when levels>0; copy into rin (dead) so scratch[1]
    # stays free as the level-0 Haar scratch during vcycle.
    if rhs !== rin
        copyto!(rin, rhs)
        rhs = rin
    end
    u = w.sol
    fill!(u, zero(T))
    vcycle!(u, rhs, 0, w)
    out = haar3!(u; inverse=true, levels=w.J, scratch=w.scratch[1])
    return T === Float64 ? copy(out) : convert(Array{Float64, 3}, out)
end

# --------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------
function run_wmg(N, kind, frames, tol, maxiter; nu=1, omega=0.9, joffset=2, real_type=Float32)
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
        w = make_wmg(a; nu=nu, omega=omega, joffset=joffset, real_type=real_type)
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
    frames, tol, maxiter, nu, omega, joffset = 30, 1e-6, 1000, 1, 0.9, 2
    real_type = Float32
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
        elseif key == "--joffset"
            joffset = parse(Int, ARGS[i+1]); i += 2
        elseif key == "--real-type"
            v = ARGS[i+1]
            real_type = v == "float32" ? Float32 : v == "float64" ? Float64 : error("unknown real type $v")
            i += 2
        else
            error("unknown argument $key")
        end
    end
    for N in Ns
        rows = run_wmg(N, kind, frames, tol, maxiter; nu=nu, omega=omega, joffset=joffset, real_type=real_type)
        println("\n== N=$N coeff=$kind tol=$tol frames=$frames nu=$nu omega=$omega joffset=$joffset real_type=$real_type")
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
            # The unstable eigenvalue is on the finest detail level (measured
            # lambda_max is largest there). Damping every level over-weakens
            # the coarse smoothing and was slower on checker/slab stress
            # fields; decay only the finest omega.
            w.omegas[1] *= 0.7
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

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
