function prose_optimized(arms, Tmax, γ, β)
    recos = Int[]
    pulled = Int[]
    n = length(arms)
    J = 1
    reservoir = randperm(n)

    # Main container sorted by LCB (descending)
    explored = ExploredArm[]

    # For each j, maintain arms in range (Zs[j-1], Zs[j]] sorted by UCB (descending)
    diff_sets = Vector{Vector{ExploredArm}}()

    # Track the Z values
    Zs = Int[0]

    reset!.(arms)
    for t in 1:Tmax
        Jmax = ceil(Int, log2(t + 1))
        if J > Jmax
            J = 1
        end

        U = (J / Jmax)^(exp(-γ))
        Z = floor(Int, t^U)

        # Add new arm to explored set if needed
        if Z > length(explored) && length(explored) < n
            new_arm_idx = reservoir[length(explored)+1]
            new_arm = ExploredArm(new_arm_idx, Inf, -Inf)
            insert_pos = searchsortedfirst(explored, new_arm, by=x -> (-x.lcb, x.idx))
            insert!(explored, insert_pos, new_arm)
        end

        Z = min(Z, length(explored))

        # Ensure we have enough structures
        if length(Zs) < J
            push!(Zs, Zs[end])############################################
        end
        if length(diff_sets) < J
            push!(diff_sets, ExploredArm[])
        end

        # Update differential sets if Z increased
        old_Z = Zs[J]
        Zs[J] = max(old_Z, Z)
        if Z > old_Z
            Zs[J] = Z
            # Add new elements to diff_sets[J]
            for pos in (old_Z+1):Z
                arm = explored[pos]
                # Insert in UCB-descending order
                insert_pos = searchsortedfirst(diff_sets[J], arm,
                    by=x -> (-x.ucb, x.idx))
                insert!(diff_sets[J], insert_pos, arm)
            end

            # Remove these arms from higher differential sets if present
            for pos in (old_Z+1):Z
                arm = explored[pos]
                for j in (J+1):length(diff_sets)
                    Zs[j] = max(Zs[j], Zs[j-1])
                    if pos <= Zs[j]
                        # Find and remove using binary search
                        idx = searchsortedfirst(diff_sets[j], arm, by=x -> (-x.ucb, x.idx))
                        if idx <= length(diff_sets[j]) && diff_sets[j][idx].idx == arm.idx
                            deleteat!(diff_sets[j], idx)
                        end
                    end
                end
            end
        end
        #@show [x.ucb for x in explored]

        #t == 50 && break
        # Find arm with highest UCB - O(J) operation
        best_ucb = -Inf
        best_arm = nothing
        best_diff_j = 0

        for j in 1:J
            if !isempty(diff_sets[j])
                candidate = diff_sets[j][1]  # First element has highest UCB
                if candidate.ucb > best_ucb
                    best_ucb = candidate.ucb
                    best_arm = candidate
                    best_diff_j = j
                end
            end
        end

        if isnothing(best_arm)
            error("No arm found to pull")
        end

        arm_idx = best_arm.idx
        arm = arms[arm_idx]

        # Pull the arm
        pull!(arm)
        push!(pulled, arm_idx)

        # Update confidence bounds
        emp_mean = empirical_mean(arm)
        new_ucb = emp_mean + sqrt(β / arm.pulls)
        new_lcb = emp_mean - sqrt(β / arm.pulls)
        #@show new_ucb
        # Create new arm object
        new_arm = ExploredArm(arm_idx, new_ucb, new_lcb)

        # Find current position of best_arm in explored using binary search

        best_pos = searchsortedfirst(explored, best_arm, by=x -> (-x.lcb, x.idx))

        # slight optimization if we do not need to replace new arm in explored (sorted by lcb)
        if ((best_pos == length(explored) || new_arm.lcb >= explored[best_pos+1].lcb)
            &&
            (best_pos == 1 || new_arm.lcb <= explored[best_pos-1].lcb))
            explored[best_pos] = new_arm
            target_j = best_diff_j
        else
            deleteat!(explored, best_pos)
            new_pos = searchsortedfirst(explored, new_arm, by=x -> (-x.lcb, x.idx))
            insert!(explored, new_pos, new_arm)

            # Find which differential set the new position belongs to
            target_j = 0
            #@show new_pos, Zs

            for j in 1:length(Zs)
                if new_pos <= Zs[j] && (j == 1 || new_pos > Zs[j-1])
                    target_j = j
                    break
                end
            end
        end
        # Update explored array

        if target_j == best_diff_j && new_arm.ucb >= best_arm.ucb
            diff_sets[best_diff_j][1] = new_arm
        else
            arm_to_insert = new_arm

            deleteat!(diff_sets[best_diff_j], 1)  # We know it's the first element
            j = target_j
            #@show target_j, best_diff_j
            # Remove from the differential set where we found it
            while j < best_diff_j
                insert_pos = searchsortedfirst(diff_sets[j], arm_to_insert, by=x -> (-x.ucb, x.idx))
                insert!(diff_sets[j], insert_pos, arm_to_insert)
                arm_to_insert = explored[Zs[j]+1]
                #@show j, Zs[j], length(diff_sets[1]), arm_to_insert.ucb
                remove_pos = searchsortedfirst(diff_sets[j], arm_to_insert, by=x -> (-x.ucb, x.idx))
                deleteat!(diff_sets[j], remove_pos)
                j += 1
            end
            while j > best_diff_j
                insert_pos = searchsortedfirst(diff_sets[j], arm_to_insert, by=x -> (-x.ucb, x.idx))
                insert!(diff_sets[j], insert_pos, arm_to_insert)
                arm_to_insert = explored[Zs[j-1]]
                remove_pos = searchsortedfirst(diff_sets[j], arm_to_insert, by=x -> (-x.ucb, x.idx))
                deleteat!(diff_sets[j], remove_pos)
                j -= 1
            end
            # Insert final arm
            insert_pos = searchsortedfirst(diff_sets[best_diff_j], arm_to_insert, by=x -> (-x.ucb, x.idx))
            insert!(diff_sets[best_diff_j], insert_pos, arm_to_insert)
        end

        # Cascading update



        # The best arm is the one with highest LCB
        hat_r = explored[1].idx

        push!(recos, hat_r)
        #if !all(explored .== test[t])
        #    #@show t
        #    #@show [x.ucb for x in explored]
        #    #@show [x.ucb for x in test[t]]
        #    break
        #end
        J += 1


    end

    return recos, pulled
end


function ose_optimized(arms, Tmax, γ, β)
    recos = Int[]
    pulled = Int[]
    n = length(arms)
    J = 1
    reservoir = randperm(n)

    # Main container sorted by LCB (descending)
    explored = ExploredArm[]
    explored_lcb = ExploredArm[]
    explored_lcb_idx = Int[]
    # For each j, maintain arms in range (Zs[j-1], Zs[j]] sorted by UCB (descending)
    diff_sets = Vector{Vector{ExploredArm}}()

    # Track the Z values
    Zs = Int[0]

    reset!.(arms)
    for t in 1:Tmax
        Jmax = floor(Int, log2(t + 1))
        if J > Jmax
            J = 1
        end

        U = (J / Jmax)^(exp(-γ))
        Z = floor(Int, t^U)

        # Add new arm to explored set if needed
        if Z > length(explored) && length(explored) < n
            new_arm_idx = reservoir[length(explored)+1]
            new_arm = ExploredArm(new_arm_idx, Inf, -Inf)
            push!(explored, new_arm)
            insert_pos = searchsortedfirst(explored_lcb, new_arm, by=x -> (-x.lcb, x.idx))
            insert!(explored_lcb, insert_pos, new_arm)
            insert!(explored_lcb_idx, insert_pos, length(explored))
        end

        Z = min(Z, length(explored))

        # Ensure we have enough structures
        if length(Zs) < J
            push!(Zs, Zs[end])############################################
        end
        if length(diff_sets) < J
            push!(diff_sets, ExploredArm[])
        end

        # Update differential sets if Z increased
        old_Z = Zs[J]
        Zs[J] = max(old_Z, Z)
        if Z > old_Z
            Zs[J] = Z
            # Add new elements to diff_sets[J]
            for pos in (old_Z+1):Z
                arm = explored[pos]
                # Insert in UCB-descending order
                insert_pos = searchsortedfirst(diff_sets[J], arm,
                    by=x -> (-x.ucb, x.idx))
                insert!(diff_sets[J], insert_pos, arm)
            end

            # Remove these arms from higher differential sets if present
            for pos in (old_Z+1):Z
                arm = explored[pos]
                for j in (J+1):length(diff_sets)
                    Zs[j] = max(Zs[j], Zs[j-1])
                    if pos <= Zs[j]
                        # Find and remove using binary search
                        idx = searchsortedfirst(diff_sets[j], arm, by=x -> (-x.ucb, x.idx))
                        if idx <= length(diff_sets[j]) && diff_sets[j][idx].idx == arm.idx
                            deleteat!(diff_sets[j], idx)
                        end
                    end
                end
            end
        end

        best_ucb = -Inf
        best_arm = nothing
        best_diff_j = 0

        for j in 1:J
            if !isempty(diff_sets[j])
                candidate = diff_sets[j][1]  # First element has highest UCB
                if candidate.ucb > best_ucb
                    best_ucb = candidate.ucb
                    best_arm = candidate
                    best_diff_j = j
                end
            end
        end

        if isnothing(best_arm)
            error("No arm found to pull")
        end

        arm_idx = best_arm.idx
        arm = arms[arm_idx]

        # Pull the arm
        pull!(arm)
        push!(pulled, arm_idx)

        # Update confidence bounds
        emp_mean = empirical_mean(arm)
        new_ucb = emp_mean + sqrt(β / arm.pulls)
        new_lcb = emp_mean - sqrt(β / arm.pulls)
        #@show new_ucb
        # Create new arm object
        new_arm = ExploredArm(arm_idx, new_ucb, new_lcb)

        delete_pos = searchsortedfirst(explored_lcb, best_arm, by=x -> (-x.lcb, x.idx))
        deleteat!(explored_lcb, delete_pos)
        best_arm_idx_in_explored = explored_lcb_idx[delete_pos]
        deleteat!(explored_lcb_idx, delete_pos)

        insert_pos = searchsortedfirst(explored_lcb, new_arm, by=x -> (-x.lcb, x.idx))
        insert!(explored_lcb, insert_pos, new_arm)
        insert!(explored_lcb_idx, insert_pos, best_arm_idx_in_explored)

        deleteat!(diff_sets[best_diff_j], 1)  # We know it's the first element
        # Insert final arm
        insert_pos = searchsortedfirst(diff_sets[best_diff_j], new_arm, by=x -> (-x.ucb, x.idx))
        insert!(diff_sets[best_diff_j], insert_pos, new_arm)
        explored[best_arm_idx_in_explored] = new_arm
        # The best arm is the one with highest LCB
        hat_r = explored_lcb[1].idx

        push!(recos, hat_r)
        #if !all(explored .== test[t])
        #    #@show t
        #    #@show [x.ucb for x in explored]
        #    #@show [x.ucb for x in test[t]]
        #    break
        #end
        J += 1


    end

    return recos, pulled
end
