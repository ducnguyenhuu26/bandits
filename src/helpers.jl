function poly_instance(K, A, α)
    return BanditArm.(shuffle(A .* [1 - (i / K)^(α) for i in 0:(K-1)]), 0., 0.)
end

function simulate_trajectories(instance, algo, Tmax, N)
    reco = zeros(Int, Tmax, N)
    pulled = zeros(Int, Tmax, N)
    trajectories_reco = zeros(Float64, Tmax, N)
    trajectories_pulled = zeros(Float64, Tmax, N)
    dts = zeros(N)
    @sync for simu in (1:N)
        @spawn begin
            arms = instance()

            t = time()
            reco[:, simu], pulled[:, simu] = algo(arms, Tmax)
            dts[simu] = time() - t

            trajectories_reco[:, simu] = [arms[reco[t, simu]].mean for t in 1:Tmax]
            trajectories_pulled[:, simu] = [arms[pulled[t, simu]].mean for t in 1:Tmax]
        end
    end
    return trajectories_reco, trajectories_pulled, dts
end


function param_to_idt(algo, K, Tmax, N, A, α, β, γ)
    prefix = ""
    if algo != "bsh"
        prefix = "β$(β)_" * prefix
        if algo != "ucb"
            prefix = "γ$(γ)_" * prefix
        end
    end
    prefix * "α$(α)_A$(A)_K$(K)_Tmax$(Tmax)_N$(N)"
end

function plot_means(simu, color; dev=true)
    T = size(simu)[1]
    N = size(simu)[2]
    m = mean(simu, dims=2)
    #sigma = std(simu, dims=2)
    sigma1 = [std([simu[t, i] for i in 1:N if simu[t, i] >= m[t]]) for t in 1:T]
    sigma2 = [std([simu[t, i] for i in 1:N if simu[t, i] <= m[t]]) for t in 1:T]

    plot!(1:T, m, color=color)
    dev && plot!(1:T, m .- sigma1, fillrange=m .+ sigma2, fillalpha=0.05, linewidth=0, fillcolor=color)
    #plot!(1:T, m, ribbon=sigma, fillalpha=0.05)
end

function plot_quantiles(simu, qlow=0.25, qup=0.75; color, dev=true, label="label", legend=:topright, quantiles=nothing)
    T = size(simu)[1]
    N = size(simu)[2]
    @show N
    med = median(simu, dims=2)
    plot!(1:T, med, color=color, linewidth=4, label=label)
    !dev && return
    if isnothing(quantiles)
        #sigma = std(simu, dims=2)

        q1s = [quantile(simu[t, :], qlow) for t in 1:T]:nothing
        q2s = [quantile(simu[t, :], qup) for t in 1:T]:nothing

        plot!(1:T, q1s, fillrange=q2s, fillalpha=0.05, linewidth=0, fillcolor=color, label=false, legend=legend)
    else
        f = 0.05
        for i in 1:fld(N + 1, 2)-1
            q = quantiles[i]
            f += 0.1 * (1 - f)
            plot!(1:T, simu[:, i], fillrange=simu[:, i+1], fillalpha=f, linewidth=0, fillcolor=color, label="$q - $(1-q)")
        end
        f = 0.05
        for i in N:-1:cld(N + 1, 2)+1
            q = quantiles[i]
            f += 0.1 * (1 - f)
            dev && plot!(1:T, simu[:, i], fillrange=simu[:, i-1], fillalpha=f, linewidth=0, fillcolor=color, label=false)
        end
    end
    #plot!(1:T, m, ribbon=sigma, fillalpha=0.05)
end

function plot_levelsets(simu, color)
    T = size(simu)[1]
    N = size(simu)[2]
    med = median(simu, dims=2)
    #sigma = std(simu, dims=2)
    eps = 0.1
    f = 0.05
    plot!(1:T, med, color=color)
    for q in (0.1:eps:0.5-eps)
        f += 0.1 * (1 - f)
        q1s = [quantile(simu[t, :], q) for t in 1:T]
        q2s = [quantile(simu[t, :], q + eps) for t in 1:T]
        plot!(1:T, q1s, fillrange=q2s, fillalpha=f, linewidth=0, fillcolor=color, label="$q")
    end
    f = 0.05
    for q in (0.9-eps:-eps:0.5)
        f += 0.1 * (1 - f)
        q1s = [quantile(simu[t, :], q) for t in 1:T]
        q2s = [quantile(simu[t, :], q + eps) for t in 1:T]
        plot!(1:T, q1s, fillrange=q2s, fillalpha=f, linewidth=0, fillcolor=color, label=false)
    end
    plot!()
    #plot!(1:T, m, ribbon=sigma, fillalpha=0.05)
end

function initialize_dicts()
    treco = Dict("bsh" => Dict(), "prose" => Dict(), "ose" => Dict(), "ucb" => Dict(), "prose_test" => Dict())
    tpulled = Dict("bsh" => Dict(), "prose" => Dict(), "ose" => Dict(), "ucb" => Dict(), "prose_test" => Dict())
    dts = Dict("bsh" => Dict(), "prose" => Dict(), "ose" => Dict(), "ucb" => Dict(), "prose_test" => Dict())

    return treco, tpulled, dts
end