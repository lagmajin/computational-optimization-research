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
circ(A, s) = mapslices(v -> circshift(v, s), A; dims=2)
dir = raw"C:\Users\lagma\AppData\Local\Temp\opencode\realdenoise"
ref = readpfm(joinpath(dir, "ref.pfm"))
frames = [readpfm(joinpath(dir, "frame_$(s).pfm")) for s in (11,22,33,44,55,66)]
P = length(ref); T = length(frames)
# カメラ移動: 真値と観測を毎フレーム平行移動する (1 フレーム 2 px)
mu = circ(ref, 2*(T-1))
K = [circ(frames[t], 2*(t-1)) for t in 1:T]
function shift_valid(A, s)
    B = circ(A, s)
    W = size(A, 2)
    if s > 0; B[:, 1:s] .= 0.0; elseif s < 0; B[:, end+s+1:end] .= 0.0; end
    B
end
function run(scheme)
    Y = copy(K[1])
    h = ones(Int, size(Y)); Kh = [[K[1][y,x]] for y in 1:size(Y,1), x in 1:size(Y,2)]
    Yh = [[Y[y,x]] for y in 1:size(Y,1), x in 1:size(Y,2)]
    for t in 2:T
        d = 2
        dhat = (t % 3 == 0) ? d + 1 : d     # 再投影の推定誤差 (1 px) を 3 フレームごとに入れる
        Yc = shift_valid(Y, dhat)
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
    return mean((Y .- mu).^2)
end
println("| scheme | MSE |")
println("|---|---:|")
res = Dict()
res[:none] = mean((K[end] .- mu).^2)
@printf("| none | %.5f |\n", res[:none])
for s in (:fixed, :svgf, :nrd, :adaptive)
    res[s] = run(s)
    @printf("| %s | %.5f |\n", s, res[s])
end
@assert res[:nrd] < res[:none]
@assert res[:fixed] > res[:none]   # 履歴を盲信すると再投影誤差で悪化する
@printf("\nadaptive %.5f vs fixed %.5f（動き・再投影誤差あり）\n", res[:adaptive], res[:fixed])
println("すべての検査に合格")
