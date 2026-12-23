using Printf, Statistics
function readpfm(path)
    io = open(path, "r"); readline(io)
    d = split(readline(io)); w = parse(Int, d[1]); h = parse(Int, d[2])
    sc = parse(Float64, readline(io))
    a = reinterpret(Float32, read(io, w*h*3*4)); close(io)
    @assert sc < 0
    c = reshape(a, 3, w, h)
    return Float64.(0.2126f0 .* c[1,:,:] .+ 0.7152f0 .* c[2,:,:] .+ 0.0722f0 .* c[3,:,:])
end
# 亜画素の平行移動（x 方向、バイリニア、範囲外は 0）
function shiftimg(A, dx)
    ny, nx = size(A)
    B = zeros(ny, nx)
    for y in 1:ny, x in 1:nx
        src = x - dx
        i0 = floor(Int, src); fr = src - i0
        if 1 <= i0 && i0 + 1 <= nx
            B[y,x] = (1-fr)*A[y,i0] + fr*A[y,i0+1]
        elseif 1 <= i0 <= nx
            B[y,x] = (1-fr)*A[y,i0]
        elseif 1 <= i0+1 <= nx
            B[y,x] = fr*A[y,i0+1]
        end
    end
    B
end
dir = raw"C:\Users\lagma\AppData\Local\Temp\opencode\realdenoise"
ref = readpfm(joinpath(dir, "ref.pfm"))
frames = [readpfm(joinpath(dir, "frame_$(s).pfm")) for s in (11,22,33,44,55,66)]
T = length(frames); v = 1.7
mu = shiftimg(ref, v*(T-1))
K = [shiftimg(frames[t], v*(t-1)) for t in 1:T]
function spatial2d(Y, varp, radius=2, k=4.0)
    Z = copy(Y)
    ny, nx = size(Y)
    for y in 1:ny, x in 1:nx
        num = 0.0; den = 0.0
        sig2 = k * max(varp[y, x], 1e-6)
        for qy in max(1, y-radius):min(ny, y+radius), qx in max(1, x-radius):min(nx, x+radius)
            wgt = exp(-(Y[y, x] - Y[qy, qx])^2 / (2 * sig2))
            num += wgt * Y[qy, qx]; den += wgt
        end
        Z[y, x] = num / den
    end
    return Z
end

function spatial2d_lap(Y, varp, radius=2, k=1.0)
    Z = copy(Y)
    ny, nx = size(Y)
    for y in 1:ny, x in 1:nx
        num = 0.0; den = 0.0
        sig = k * sqrt(max(varp[y, x], 1e-6))
        for qy in max(1, y-radius):min(ny, y+radius), qx in max(1, x-radius):min(nx, x+radius)
            wgt = exp(-abs(Y[y, x] - Y[qy, qx]) / sig)
            num += wgt * Y[qy, qx]; den += wgt
        end
        Z[y, x] = num / den
    end
    return Z
end

function run(scheme, kf=4.0, mode=:gauss)
    Y = copy(K[1]); h = ones(Int, size(Y))
    Kh = [[K[1][y,x]] for y in 1:size(Y,1), x in 1:size(Y,2)]
    Yh = [[Y[y,x]] for y in 1:size(Y,1), x in 1:size(Y,2)]
    for t in 2:T
        dhat = (t % 3 == 0) ? v + 0.4 : v   # 再投影の推定誤差 0.4 px
        Yc = shiftimg(Y, dhat)
        for y in 1:size(Y,1), x in 1:size(Y,2)
            k = K[t][y,x]; beta = 0.0
            if Yc[y,x] == 0.0
                beta = 0.0
            elseif scheme == :fixed
                beta = 0.8
            elseif scheme == :svgf
                h[y,x] = abs(k - Yc[y,x]) > 0.1 ? 1 : min(h[y,x]+1, 8)
                beta = h[y,x]/(h[y,x]+1)
            elseif scheme == :nrd
                Yc[y,x] = clamp(Yc[y,x], k-0.1, k+0.1); beta = 0.8
            elseif scheme == :adaptive
                push!(Kh[y,x], k); push!(Yh[y,x], Yc[y,x])
                length(Kh[y,x]) > 4 && (popfirst!(Kh[y,x]); popfirst!(Yh[y,x]))
                n = length(Kh[y,x])
                if n < 3; beta = 0.5
                else
                    VK = var(Kh[y,x]); VY = var(Yh[y,x]); C = cov(Kh[y,x], Yh[y,x]); b = mean(Yh[y,x])-mean(Kh[y,x])
                    den = VK+VY-2C+b^2
                    beta = den <= 1e-12 ? 0.5 : clamp((VK-C)/den, 0.0, 1.0)
                end
            end
            Y[y,x] = (1-beta)*k + beta*Yc[y,x]
        end
    end
    # SVGF と同じく、同フレーム内の空間窓から分散を推定する
    V = K[end]
    varp = zeros(size(V))
    rr = 2
    for y in 1:size(V,1), x in 1:size(V,2)
        vals = Float64[]
        for qy in max(1,y-rr):min(size(V,1),y+rr), qx in max(1,x-rr):min(size(V,2),x+rr)
            push!(vals, V[qy,qx])
        end
        varp[y,x] = var(vals)
    end
    Ys = mode == :gauss ? spatial2d(Y, varp, 2, kf) : spatial2d_lap(Y, varp, 2, kf)
    return mean((Y .- mu).^2), mean((Ys .- mu).^2)
end
println("| scheme | MSE（時間のみ） | MSE（+分散ガイド空間） |"); println("|---|---:|---:|")
res = Dict(); res[:none] = mean((K[end] .- mu).^2)
@printf("| none | %.5f | - |\n", res[:none])
for s in (:fixed, :svgf, :nrd, :adaptive)
    r1, r2 = run(s); res[s] = r1; res[Symbol(string(s) * "_sp")] = r2
    @printf("| %s | %.5f | %.5f |\n", s, r1, r2)
end
println("\n| scheme | k=0.25 | k=1 | k=4 | k=16 | k=64 |")
println("|---|---:|---:|---:|---:|---:|")
for s in (:fixed, :svgf, :nrd, :adaptive)
    vals = [run(s, k)[2] for k in (0.25, 1.0, 4.0, 16.0, 64.0)]
    @printf("| %s | %.5f | %.5f | %.5f | %.5f | %.5f |\n", s, vals...)
end
println("
| scheme | lap k=0.5 | lap k=1 | lap k=2 |")
println("|---|---:|---:|---:|")
for s in (:fixed, :svgf, :nrd, :adaptive)
    vals = [run(s, k, :lap)[2] for k in (0.5, 1.0, 2.0)]
    @printf("| %s | %.5f | %.5f | %.5f |\n", s, vals...)
end
@assert res[:adaptive] < res[:fixed]
@assert res[:adaptive] < res[:none]
@assert res[:svgf] < res[:none]
@printf("\nadaptive %.5f vs fixed %.5f（亜画素再投影）\n", res[:adaptive], res[:fixed])
println("すべての検査に合格")
