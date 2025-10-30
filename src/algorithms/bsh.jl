function bsh(arms, Tmax)
    n = length(arms)
    recommendations = Int[]
    pulled = Int[]
    reset!.(arms)
    t = 1
    B = 0  # Number of opened brackets

    # Each bracket maintains its own state
    brackets = []  # Arm indices for each bracket
    surviving_arms = []  # Currently surviving arms in each bracket
    bracket_stages = []  # Current stage in SH for each bracket
    stage_pulls = []  # Pulls completed in current stage
    bracket_budgets = []  # Current budget for each bracket's DSH
    bracket_recommendations = []  # Best arm found by each bracket
    bracket_empirical_means = []  # Empirical mean of best arm in each bracket

    b = 1  # Current bracket being pulled

    while t <= Tmax
        # Check if we need to open a new bracket
        if t >= B * 2^B
            B += 1
            u = min(2^B, n)

            # Sample bracket (with replacement if u < n)
            if u < n
                bracket = [rand(1:n) for _ in 1:u]
            else
                bracket = collect(1:n)
            end

            push!(brackets, bracket)
            push!(surviving_arms, copy(bracket))
            push!(bracket_stages, 1)
            push!(stage_pulls, 0)
            push!(bracket_budgets, ceil(Int, u * log2(u)))
            push!(bracket_recommendations, bracket[1])  # arbitrary initial
            push!(bracket_empirical_means, -Inf)
        end

        # Only process if we have brackets
        if B > 0
            # Get current bracket info
            current_bracket = brackets[b]
            current_surviving = surviving_arms[b]

            if !isempty(current_surviving)
                # Calculate pulls per arm for current stage
                num_stages = ceil(Int, log2(length(current_bracket)))
                T = bracket_budgets[b]
                pulls_per_arm = max(1, floor(Int, T / (length(current_surviving) * num_stages)))

                # Determine which arm to pull (round-robin within surviving arms)
                arm_index_in_surviving = (stage_pulls[b] % length(current_surviving)) + 1
                arm_to_pull = current_surviving[arm_index_in_surviving]

                # Pull the arm
                pull!(arms[arm_to_pull])
                push!(pulled, arm_to_pull)
                stage_pulls[b] += 1

                # Check if current stage is complete
                if stage_pulls[b] >= length(current_surviving) * pulls_per_arm
                    # Eliminate bottom half based on empirical means
                    if length(current_surviving) > 1
                        emp_means = empirical_mean.(arms[arm] for arm in current_surviving)
                        med = median(emp_means)
                        surviving_arms[b] = [current_surviving[i] for i in 1:length(current_surviving) if emp_means[i] >= med]
                    end

                    # Reset for next stage
                    stage_pulls[b] = 0
                    bracket_stages[b] += 1

                    # Check if SH is complete (only one arm left or all stages done)
                    if length(surviving_arms[b]) == 1 || bracket_stages[b] > num_stages
                        # Update recommendation
                        best_arm = surviving_arms[b][1]
                        bracket_recommendations[b] = best_arm
                        bracket_empirical_means[b] = empirical_mean(arms[best_arm])

                        # Start new DSH run with doubled budget
                        bracket_budgets[b] *= 2
                        surviving_arms[b] = copy(current_bracket)
                        bracket_stages[b] = 1
                        stage_pulls[b] = 0
                    end
                end
            end

            # Select output: arm from bracket with highest empirical mean
            best_bracket_idx = 1
            best_mean = -Inf

            for i in 1:B
                if bracket_empirical_means[i] > best_mean
                    best_mean = bracket_empirical_means[i]
                    best_bracket_idx = i
                end
            end

            if best_mean > -Inf
                push!(recommendations, bracket_recommendations[best_bracket_idx])
            else
                # No bracket has finished yet, output arbitrary arm
                push!(recommendations, 1)
            end

            # Move to next bracket (round-robin)
            b = b < B ? b + 1 : 1
        else
            # No brackets yet, output arbitrary arm
            push!(recommendations, 1)
        end

        t += 1
    end

    return recommendations, pulled
end