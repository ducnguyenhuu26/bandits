#include "adaptive.hpp"
#include "baselines.hpp"
#include "environment.hpp"

#include <iostream>
#include <stdexcept>

using namespace bai;

void require(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void trace() {
    std::vector<int> order(16);
    std::iota(order.begin(), order.end(), 0);
    Adaptive policy(16, order, Options{});
    const std::vector<int> ids{0, 1, 2, 0, 3, 4, 5, 2, 0, 0};
    const std::vector<int> rewards{1, 0, 1, 1, 0, 1, 0, 0, 0, 1};
    for (size_t t = 0; t < ids.size(); ++t) {
        const int id = policy.action();
        require(id == ids[t], "Hand trace action mismatch");
        policy.observe(id, rewards[t]);
        policy.validate();
        if (t == 8) {
            require(policy.pending == 0 && policy.arms[0].count == 3,
                    "Pending winner mismatch");
            require(policy.rows[1].starts_perfect == 0,
                    "Premature survival counter");
        }
    }
    require(policy.rows[0].promotions == 2 &&
            policy.rows[1].promotions == 1 &&
            policy.rows[0].starts_perfect == 2 &&
            policy.rows[0].finishes_perfect == 1 &&
            policy.rows[1].starts_perfect == 1 &&
            policy.rows[1].finishes_perfect == 0, "Counter mismatch");
    require(policy.rows[0].survival == 0.5 && policy.rows[1].survival == 0.375,
            "Snapshot changed during sweep");
}

void check_streams() {
    const int n = 512;
    std::vector<int> order(n);
    std::iota(order.begin(), order.end(), 0);
    for (const auto& mode : {"local_winner", "local_loser", "local_both",
                             "fixed_beta12", "fixed_beta15", "fixed_cap", "fixed_triple",
                             "ours", "no_reserve", "fixed_beta13", "known_moments",
                             "local_triple", "naive_survival", "empirical_readout",
                             "known_beta13", "no_reserve_known_beta13"}) {
        for (int stream = 0; stream < 3; ++stream) {
            Adaptive policy(n, order, Options{}, mode, moments(distribution("uniform")));
            for (int t = 0; t < n; ++t) {
                const int id = policy.action();
                const int reward = stream < 2 ? stream : mix(t) % 2;
                policy.observe(id, reward);
                policy.validate();
                require(policy.arms[policy.native()].active, "Inactive recommendation");
            }
        }
    }
}

void matched_quota_checks() {
    const int n = 2048;
    Environment env(n, 1234, "beta_1_3");
    Adaptive global(n, env.order, Options{}, "fixed_beta13");
    Adaptive local(n, env.order, Options{}, "fixed_triple");
    bool changed = false;
    for (int t = 0; t < n; ++t) {
        const int first = global.action();
        const int second = local.action();
        changed |= first != second;
        global.observe(first, env.reward(first, global.arms[first].count));
        local.observe(second, env.reward(second, local.arms[second].count));
        require(global.discoveries == local.discoveries, "Discovery quotas differ");
        require(global.remaining == local.remaining, "Batch lengths differ");
        for (size_t i = 0; i < global.rows.size(); ++i) {
            require(global.rows[i].promotions == local.rows[i].promotions,
                    "Promotion quotas differ");
        }
    }
    require(changed, "Screening comparison is uninformative");
}

void prior_checks() {
    PairPrior prior;
    prior.update(Arm{}, 1, 1);
    prior.update(Arm{1, 1, true}, 1, 1);
    require(prior.a == 1 && prior.b == 1, "Snapshot changed mid-batch");
    prior.update(Arm{}, 0, 2);
    require(prior.a == 0.5 && prior.b == 0.5, "Incorrect pair prior");
    prior.update(Arm{1, 0, true}, 1, 2);
    prior.update(Arm{2, 2, true}, 0, 2);
    require(prior.trials == 1 && prior.repeats == 1, "Ineligible pair");
}

void baseline_checks() {
    for (int n : {1, 2, 3, 16, 128, 512}) {
        Environment env(n, 43, "beta_1_3");
        UniformSearch us(n, env.order);
        BoxThirding b3(n, env.order);
        BracketSH bsh(n, env.order, 57);
        Prose prose(n, env.order, Options{});
        for (Policy* p : std::vector<Policy*>{&us, &b3, &bsh, &prose}) {
            for (int t = 0; t < n; ++t) {
                const int id = p->action();
                require(id >= 0 && id < n, "Invalid selected arm");
                p->observe(id, env.reward(id, p->arms[id].count));
                const int rec = p->native();
                require(rec >= 0 && p->arms[rec].count > 0,
                        "Unobserved recommendation");
            }
        }
    }
}

void fixture(uint64_t seed, int n) {
    std::vector<int> order(n);
    std::iota(order.begin(), order.end(), 0);
    Adaptive policy(n, order, Options{});
    for (int t = 0; t < n; ++t) {
        const int id = policy.action();
        const uint64_t coordinate = (static_cast<uint64_t>(id) << 32) |
            static_cast<uint32_t>(policy.arms[id].count);
        const int reward = uniform(seed ^ coordinate) < 0.25 + (seed % 5) * 0.15;
        policy.observe(id, reward);
        policy.validate();
        std::cout << id << ',' << reward << ',' << policy.native() << '\n';
    }
}

int main(int argc, char** argv) {
    if (argc == 3) {
        fixture(std::stoull(argv[1]), std::stoi(argv[2]));
        return 0;
    }
    trace();
    check_streams();
    baseline_checks();
    matched_quota_checks();
    prior_checks();
    std::cout << "All policy tests passed\n";
}

