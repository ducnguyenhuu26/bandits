mutable struct BanditArm
    mean::Float64
    pulls::Int
    reward_sum::Float64
end

# Pull an arm and get reward
function pull!(arm::BanditArm, σ::Float64=1.0)
    reward = arm.mean + σ * randn()
    arm.pulls += 1
    arm.reward_sum += reward
    return reward
end

# Get empirical mean
function empirical_mean(arm::BanditArm)
    return arm.pulls > 0 ? arm.reward_sum / arm.pulls : -Inf
end

# Reset arm statistics
function reset!(arm::BanditArm)
    arm.pulls = 0
    arm.reward_sum = 0.0
end

struct ExploredArm
    idx::Int
    ucb::Float64
    lcb::Float64
end

Base.isless(a::ExploredArm, b::ExploredArm) = (a.ucb, -a.idx) < (b.ucb, -a.idx)