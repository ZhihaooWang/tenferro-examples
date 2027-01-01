# Independent Julia LinearAlgebra CPU reference; private JSONL output.
using LinearAlgebra
BLAS.set_num_threads(1)

function readmatrix(path)
    open(path) do f
        String(read(f,8)) == "PCAOMICS" || error("invalid matrix magic")
        n,p=Int(ltoh(read(f,UInt64))),Int(ltoh(read(f,UInt64)))
        2<=n<=p && n<=20_000_000÷p || error("invalid dimensions")
        x=Matrix{Float64}(undef,n,p)
        read!(f,x)
        eof(f) || error("unexpected trailing bytes")
        all(isfinite,x)||error("non-finite matrix")
        # The published input is little-endian; Linux CPU benchmark is little-endian.
        ENDIAN_BOM==0x04030201 || error("only little-endian hosts supported")
        x
    end
end

function modes(x,floor,gram)
    n,p=size(x)
    if !gram
        f=svd(x;full=false)
        c=max(eps(Float64)*max(n,p)*f.S[1],floor)
        r=count(>(c),f.S)
        return (f.U[:,1:r],f.S,Matrix(f.Vt[1:r,:]'),r,c)
    end
    e=eigen(Symmetric(x*x'))
    λ=reverse(e.values)
    c=max(eps(Float64)*max(n,p)*max(λ[1],0.0),floor^2)
    any(<(-c),λ) && error("significantly negative Gram eigenvalue")
    r=count(>(c),λ)
    s=sqrt.(max.(λ,0.0))
    u=reverse(e.vectors;dims=2)[:,1:r]
    v=r>0 ? (x'*u)./reshape(s[1:r],1,:) : zeros(p,0)
    (u,s,v,r,sqrt(c))
end

function run(path,repeats)
    raw=readmatrix(path)
    n,p=size(raw)
    floor=eps(Float64)*max(n,p)*norm(raw)
    delta=raw .- raw[1:1,:]
    x=delta .- sum(delta;dims=1)./n
    saved=[modes(x,floor,false),modes(x,floor,true)]
    for gram in (false,true)
        start=time_ns()
        while (time_ns()-start)/1e9 < 2.0
            modes(x,floor,gram)
        end
    end
    times=[Float64[],Float64[]]
    for i in 0:repeats+4
        for j in (iseven(i) ? (1,2) : (2,1))
            start=time_ns()
            result=modes(x,floor,j==2)
            elapsed=(time_ns()-start)/1e6
            if i>=5;push!(times[j],elapsed);end
        end
    end
    for j in 1:2
        u,s,v,r,c=saved[j]
        err=norm((u.*reshape(s[1:r],1,:))*v'-x)/norm(x)
        ortho=r>0 ? max(maximum(abs,u'*u-I),maximum(abs,v'*v-I)) : 0.0
        route=j==1 ? "svd" : "gram"
        # Finite Float64 vectors print as JSON-compatible lists when nonempty.
        println("{\"backend\":\"julia\",\"version\":\"$(VERSION)\",\"route\":\"$route\",\"n\":$n,\"p\":$p,\"rank\":$r,\"cutoff\":$c,\"singular\":$(s),\"leading_left_colmajor\":$(vec(u[:,1:min(5,r)])),\"reconstruction\":$err,\"orthogonality\":$ortho,\"times_ms\":$(times[j])}")
    end
end
run(ARGS[1],length(ARGS)>=2 ? parse(Int,ARGS[2]) : 15)
