# 実レンダラ入力での履歴混合の比較
# raytracing-research の 900球シーンを 64²・4 spp で 6 フレーム（独立 seed）と
# 256 spp の参照を rt_render で描画し、PFM（輝度）を読んで比較する。
# フレームは C:\Users\lagma\AppData\Local\Temp\opencode\realdenoise に生成したものを読む。
using Printf, Statistics
function readpfm(path)
    io = open(path, "r")
    readline(io)
    d = split(readline(io)); w = parse(Int, d[1]); h = parse(Int, d[2])
    sc = parse(Float64, readline(io))
    a = reinterpret(Float32, read(io, w*h*3*4)); close(io)
    @assert sc < 0
    c = reshape(a, 3, w, h)
    return 0.2126f0 .* c[1,:,:] .+ 0.7152f0 .* c[2,:,:] .+ 0.0722f0 .* c[3,:,:]
end
dir = raw"C:\Users\lagma\AppData\Local\Temp\opencode\realdenoise"
ref = Float64.(readpfm(joinpath(dir, "ref.pfm")))
frames = [Float64.(readpfm(joinpath(dir, "frame_$(s).pfm"))) for s in (11,22,33,44,55,66)]
P = length(ref); T = length(frames)
K = reduce(hcat, vec.(frames))          # P x T
mu = vec(ref)
function run(scheme)
    Y = zeros(P); Y .= K[:,1]
    h = ones(Int, P); Kh = [ [K[p,1]] for p in 1:P ]; Yh = [ [Y[p]] for p in 1:P ]
    for t in 2:T
        for p in 1:P
            Yc = Y[p]; beta = 0.0
            if scheme == :fixed
                beta = 0.8
            elseif scheme == :svgf
                h[p] = abs(K[p,t]-Yc) > 3*std(frames[1]) ? 1 : min(h[p]+1, 8)
                beta = h[p]/(h[p]+1)
            elseif scheme == :nrd
                sd = std(frames[1]); Yc = clamp(Yc, K[p,t]-3sd, K[p,t]+3sd); beta = 0.8
            elseif scheme == :adaptive
                push!(Kh[p], K[p,t]); push!(Yh[p], Yc)
                length(Kh[p]) > 4 && (popfirst!(Kh[p]); popfirst!(Yh[p]))
                n = length(Kh[p])
                if n < 3; beta = 0.5
                else
                    VK = var(Kh[p]); VY = var(Yh[p]); C = cov(Kh[p], Yh[p]); b = mean(Yh[p])-mean(Kh[p])
                    den = VK+VY-2C+b^2
                    beta = den <= 1e-12 ? 0.5 : clamp((VK-C)/den, 0.0, 1.0)
                end
            end
            Y[p] = (1-beta)*K[p,t] + beta*Yc
        end
    end
    return mean((Y .- mu).^2)
end
println("| scheme | MSE |")
println("|---|---:|")
res = Dict()
res[:none] = mean((K[:,end] .- mu).^2)
@printf("| none | %.5f |\n", res[:none])
for s in (:fixed, :svgf, :nrd, :adaptive)
    res[s] = run(s)
    @printf("| %s | %.5f |\n", s, res[s])
end
for s in (:fixed, :svgf, :nrd, :adaptive)
    @assert res[s] < res[:none] (s, res[s], res[:none])
end
@printf("\nadaptive %.5f vs fixed %.5f（実レンダラ入力）\n", res[:adaptive], res[:fixed])
println("すべての検査に合格")
