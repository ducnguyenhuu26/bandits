function ucb_optimized(arms, Tmax, β)
    recommendations = []
    pulled = []
    n = length(arms)

    #reservoir = randperm(n)

    # Two sorted sets: UCB (descending) and LCB (descending), with idx as tiebreaker
    explored_ucb = ExploredArm.(1:n, Inf, -Inf)
    explored_lcb = ExploredArm.(1:n, Inf, -Inf)

    reset!.(arms)

    for t in 1:Tmax
        # Find the best UCB arm in the first Z arms
        best_ucb_idx = 1

        hat_a = explored_ucb[best_ucb_idx]
        arm_idx = hat_a.idx
        arm = arms[arm_idx]

        # Pull the arm
        pull!(arm)
        push!(pulled, arm_idx)

        # Update confidence bounds
        empirical_mean = arm.reward_sum / arm.pulls
        new_ucb = empirical_mean + sqrt(β / arm.pulls)
        new_lcb = empirical_mean - sqrt(β / arm.pulls)

        # Remove from explored_ucb
        deleteat!(explored_ucb, best_ucb_idx)

        # Remove from explored_lcb using searchsortedfirst
        lcb_remove_pos = searchsortedfirst(explored_lcb, hat_a,
            by=x -> (-x.lcb, x.idx))
        # Check if we found the exact arm

        deleteat!(explored_lcb, lcb_remove_pos)


        # Create updated arm
        updated_arm = ExploredArm(arm_idx, new_ucb, new_lcb)

        # Insert into explored_ucb (sorted by UCB descending, then idx ascending)
        ucb_insert_idx = searchsortedfirst(explored_ucb, updated_arm,
            by=x -> (-x.ucb, x.idx))
        insert!(explored_ucb, ucb_insert_idx, updated_arm)

        # Insert into explored_lcb (sorted by LCB descending, then idx ascending)
        lcb_insert_idx = searchsortedfirst(explored_lcb, updated_arm,
            by=x -> (-x.lcb, x.idx))
        insert!(explored_lcb, lcb_insert_idx, updated_arm)


        # The best arm by LCB is always the first one in explored_lcb
        if !isempty(explored_lcb)
            hat_r = explored_lcb[1].idx
            push!(recommendations, hat_r)
        end

    end

    return recommendations, pulled
end