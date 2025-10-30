using Base.Threads
using Statistics
using Random
using Plots
using DataStructures
include("bandits.jl")
include("algorithms/bsh.jl")
include("algorithms/prose.jl")
include("algorithms/naive_ucb.jl")
include("helpers.jl")

devs = OrderedDict("prose" => true, "bsh" => true, "ose" => false, "ucb" => false)
algos = ["prose", "bsh", "ose", "ucb"]

treco, tpulled, dts = initialize_dicts()
algos = ["prose", "bsh", "ose", "ucb"]


function compute_trajectories(K, Tmax, N, A, α, β, γ; ucb=true, quantiles=nothing, algos=["prose", "bsh", "ose", "ucb"])
    algo_funcs = OrderedDict(
        "prose" => (arms, T) -> prose_optimized(arms, T, γ, β),
        "bsh" => bsh,
        "ose" => (arms, T) -> ose_optimized(arms, T, γ, β)
    )
    if ucb
        algo_funcs["ucb"] = ((arms, T) -> ucb_optimized(arms, T, β))
    end
    output = Dict()
    for (algo, algo_func) in algo_funcs
        algo ∉ algos && continue
        println("computing trajectories for algo $algo")
        idt_algo = param_to_idt(algo, K, Tmax, N, A, α, β, γ)
        if idt_algo ∉ keys(treco[algo])
            reco, pulled, dt = simulate_trajectories(() -> poly_instance(K, A, α), algo_func, Tmax, N)
            reco = A .- reco
            pulled = cumsum(A .- pulled, dims=1) # cumulative regret
            if !isnothing(quantiles) # optimization of memory
                reco = hcat([[quantile(reco[t, :], q) for t in 1:Tmax] for q in quantiles]...)
                pulled = hcat([[quantile(pulled[t, :], q) for t in 1:Tmax] for q in quantiles]...)
            end
            treco[algo][idt_algo], tpulled[algo][idt_algo], dts[algo][idt_algo] = reco, pulled, dt

        else
            println("using cached trajectory")
        end
        output[algo] = "time for $algo: 
        mean: $(trunc(mean(dts[algo][idt_algo]), digits=4))s 
        min: $(trunc(minimum(dts[algo][idt_algo]), digits=4))s
        max: $(trunc(maximum(dts[algo][idt_algo]), digits=4))s"
    end
    for (algo, algo_func) in algo_funcs
        algo ∉ algos && continue
        println(output[algo])
    end
end


#%% plot simple regrets
function plot1(K, Tmax, N, A, α, β, γ; type="simple", quantiles=nothing, dev=true, plotvline=true, cinit=1, algos=["prose", "bsh", "ose", "ucb"])
    devs = OrderedDict("prose" => dev, "bsh" => dev, "ose" => false, "ucb" => false) #plot deviations
    plot!(xscale=:log10, ylims=(0, 1),
        size=(1500, 1000), legendfontsize=14, margin=10Plots.mm,
        xlabel="Time step (log scale)",
        ylabel="Simple regret",
        xguidefont=font(30),
        yguidefont=font(30),
        tickfont=font(20)
    )

    c = cinit
    for algo in algos
        dev = devs[algo]
        println("plotting $algo")
        idt_algo = param_to_idt(algo, K, Tmax, N, A, α, β, γ)
        regret = type == "simple" ? treco[algo][idt_algo] : tpulled[algo][idt_algo]
        plot!(label=algo)
        label = algo
        if algo != "bsh"
            label *= " (\$\\beta = $β\$)"
        end
        plot_quantiles(regret; color=palette(:default)[c], dev=dev, label=label, quantiles=quantiles)
        c += 1
    end
    plotvline && vline!([K], label="\$t = K\$", color="black")
end

#%%
K = 1000
Tmax = 10000
N = 504
A = 1
α = 1
β = 10
γ = 0
quantiles = [0.25, 0.5, 0.75]
compute_trajectories(K, Tmax, N, A, α, β, γ; quantiles=quantiles)
p0 = plot()
plot1(K, Tmax, N, A, α, β, γ; quantiles=quantiles)
ylims!(0, 0.3)
plot!(title="\$\\alpha = $(α)\$", titlefont=titlefont, legendfontsize=20)
plot!(ylabel="", xlabel="")

#%% quick test, simple regret, alpha=2
K = 1000
Tmax = 10000
N = 504
A = 1
α = 2
β = 10
γ = 0
quantiles = [0.25, 0.5, 0.75]
compute_trajectories(K, Tmax, N, A, α, β, γ; quantiles=quantiles)
p1 = plot()
plot1(K, Tmax, N, A, α, β, γ; quantiles=quantiles)
ylims!(0, 0.3)
plot!(title="\$\\alpha = $(α)\$", titlefont=titlefont, legendfontsize=20)
plot!(ylabel="", xlabel="")

#%%alpha= 0.5
K = 1000
Tmax = 10000
N = 500
A = 1
α = 0.5
β = 10
γ = 0
quantiles = [0.25, 0.5, 0.75]
compute_trajectories(K, Tmax, N, A, α, β, γ; quantiles=quantiles)
p2 = plot()
plot1(K, Tmax, N, A, α, β, γ; quantiles=quantiles)
ylims!(0, 0.8)
plot!(title="\$\\alpha = $(α)\$", legend=false, titlefont=titlefont)

#%% quick test, simple regret, alpha=0.25

K = 1000
Tmax = 10000
N = 500
A = 1
α = 0.25
β = 10
γ = 0
quantiles = [0.25, 0.5, 0.75]
compute_trajectories(K, Tmax, N, A, α, β, γ; quantiles=quantiles)
p3 = plot()
plot1(K, Tmax, N, A, α, β, γ; quantiles=quantiles)
ylims!(0, 1)
plot!(ylabel="", legend=false, title="\$\\alpha = $(α)\$", titlefont=titlefont)

#%%
plot(p0, p1, p2, p3, layout=(2, 2), size=(2500, 2000))
#savefig("julia/plots/simple_quick.png")


#%% quick test, cumulative regret
K = 100
Tmax = 100000
N = 50
A = 1
α = 1
β = 10
γ = 0
quantiles = [0.25, 0.5, 0.75]
compute_trajectories(K, Tmax, N, A, α, β, γ; quantiles=quantiles)
pc1 = plot()
plot1(K, Tmax, N, A, α, β, γ; quantiles=quantiles, type="cumulative", dev=false)
ylims!(1, 10000)
xlims!(10, Tmax)
plot!(yscale=:log10, legend=:topleft, ylabel="Cumulative regret (log scale)")
plot!(title="\$\\alpha = $(α)\$", titlefont=titlefont, legendfontsize=legendfontsize)

#%% quick test, cumulative regret
K = 100
Tmax = 100000
N = 50
A = 1
α = 0.5
β = 10
γ = 0
quantiles = [0.25, 0.5, 0.75]
compute_trajectories(K, Tmax, N, A, α, β, γ; quantiles=quantiles)
pc2 = plot()
plot1(K, Tmax, N, A, α, β, γ; quantiles=quantiles, type="cumulative", dev=false)
ylims!(1, 10000)
xlims!(10, Tmax)
plot!(yscale=:log10, legend=:topleft, ylabel="Cumulative regret (log scale)")
plot!(title="\$\\alpha = $(α)\$", titlefont=titlefont, ylabel="", legend=false)

#%%
plot(pc1, pc2, size=(2500, 1200), margin=20Plots.mm)
#savefig("julia/plots/cumulative_quick.png")

#%% quick test, level sets

K = 1000
Tmax = 10000
N = 502
A = 1
α = 1
β = 10
γ = 0
quantiles = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]

compute_trajectories(K, Tmax, N, A, α, β, γ; quantiles=quantiles, algos=["prose"])
plot()
plot1(K, Tmax, N, A, α, β, γ; quantiles=quantiles, algos=["prose"])
ylims!(0, 0.7)
plot!()

#%%  quick test, influence beta
K = 1000
Tmax = 10000
N = 1000
A = 1
α = 1
γ = 0
quantiles = [0.5]
p1 = plot()
c = 1
βs = [1, 5, 10, 50]
for β in βs
    algos = c == length(βs) ? ["prose", "bsh"] : ["prose"]
    c += 1
    compute_trajectories(K, Tmax, N, A, α, β, γ; quantiles=quantiles, algos=algos)
    plot1(K, Tmax, N, A, α, β, γ; quantiles=quantiles, algos=algos, dev=false, plotvline=false, cinit=c)
end
plot!(xlabel="", title="\$\\alpha = $(α)\$", titlefont=titlefont)
ylims!(0, 0.7)
p2 = plot()
c = 1
βs = [1, 5, 10, 50]
for β in βs
    algos = c == length(βs) ? ["ose", "bsh"] : ["ose"]
    c += 1
    compute_trajectories(K, Tmax, N, A, α, β, γ; quantiles=quantiles, algos=algos)
    plot1(K, Tmax, N, A, α, β, γ; quantiles=quantiles, algos=algos, dev=false, plotvline=false, cinit=c)
end
ylims!(0, 0.7)
plot!(size=(2000, 1000), xlabel="", ylabel="", title="\$\\alpha = $(α)\$", titlefont=titlefont)
plot!(margin=15Plots.mm)
plot(p1, p2)
#%%
K = 1000
Tmax = 10000
N = 1000
A = 1
α = 0.5
γ = 0
quantiles = [0.5]
p3 = plot()
c = 1
βs = [1, 5, 10, 50]
for β in βs
    algos = c == length(βs) ? ["prose", "bsh"] : ["prose"]
    c += 1
    compute_trajectories(K, Tmax, N, A, α, β, γ; quantiles=quantiles, algos=algos)
    plot1(K, Tmax, N, A, α, β, γ; quantiles=quantiles, algos=algos, dev=false, plotvline=false, cinit=c)
end
ylims!(0, 0.7)
plot!(legend=false, title="\$\\alpha = $(α)\$", titlefont=titlefont)
p4 = plot()
c = 1
βs = [1, 5, 10, 50]
for β in βs
    algos = c == length(βs) ? ["ose", "bsh"] : ["ose"]
    c += 1
    compute_trajectories(K, Tmax, N, A, α, β, γ; quantiles=quantiles, algos=algos)
    plot1(K, Tmax, N, A, α, β, γ; quantiles=quantiles, algos=algos, dev=false, plotvline=false, cinit=c)
end
ylims!(0, 0.7)
plot!(size=(2000, 1000), title="\$\\alpha = $(α)\$", titlefont=titlefont)
plot!(margin=15Plots.mm, legend=false, ylabel="", legendfontsize=legendfontsize)
plot(p1, p2)

#%%
plot(p1, p2, p3, p4, size=(2500, 2000), margin=20Plots.mm, legendfontsize=legendfontsize)
savefig("julia/plots/influence_beta_quick.png")


#%% quick test, simple regret, alpha=1, less noise (stronger signal)
titlefont = 35
legendfontsize = 20
K = 1000
Tmax = 10000
N = 504
A = 10
α = 1
β = 10
γ = 0
quantiles = [0.25, 0.5, 0.75]
compute_trajectories(K, Tmax, N, A, α, β, γ; quantiles=quantiles)
p0 = plot()
plot1(K, Tmax, N, A, α, β, γ; quantiles=quantiles)
ylims!(0, A / 2)
plot!(title="\$\\alpha = $(α)\$", titlefont=titlefont, xlabel="", legend=false)
#%% quick test, simple regret, alpha=2

K = 1000
Tmax = 10000
N = 504
A = 10
α = 2
β = 10
γ = 0
quantiles = [0.25, 0.5, 0.75]
compute_trajectories(K, Tmax, N, A, α, β, γ; quantiles=quantiles)
p1 = plot()
plot1(K, Tmax, N, A, α, β, γ; quantiles=quantiles)
ylims!(0, A / 4)
plot!(title="\$\\alpha = $(α)\$", titlefont=titlefont, legendfontsize=20)
plot!(ylabel="", xlabel="")

#%%alpha= 0.5
K = 1000
Tmax = 10000
N = 500
A = 10
α = 0.5
β = 10
γ = 0
quantiles = [0.25, 0.5, 0.75]
compute_trajectories(K, Tmax, N, A, α, β, γ; quantiles=quantiles)
p2 = plot()
plot1(K, Tmax, N, A, α, β, γ; quantiles=quantiles)
ylims!(0, A / 2)
plot!(title="\$\\alpha = $(α)\$", legend=false, titlefont=titlefont)

#%% quick test, simple regret, alpha=0.25

K = 1000
Tmax = 10000
N = 100
A = 10
α = 0.25
β = 10
γ = 0
quantiles = [0.25, 0.5, 0.75]
compute_trajectories(K, Tmax, N, A, α, β, γ; quantiles=quantiles)
p3 = plot()
plot1(K, Tmax, N, A, α, β, γ; quantiles=quantiles)
ylims!(0, A)
plot!(ylabel="", legend=false, title="\$\\alpha = $(α)\$", titlefont=titlefont)

#%%
plot(p0, p1, p2, p3, layout=(2, 2), size=(2500, 2000))
#savefig("julia/plots/simple_quick_less_noise.png")