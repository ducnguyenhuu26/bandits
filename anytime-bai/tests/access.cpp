// E2 access diagnostic (docs/PAPER_PLAN.md). Extends tests/lineage.cpp to B3
// and the learned schedule with a policy-agnostic access measure.
//
// Usage: access <first_seed> <count> <horizon> [law=beta_1_3] [prior_b=3]
// One CSV row per (seed, method, dyadic checkpoint t >= 64).
//
// Access at depth m (m = largest dyadic <= t^(8/35), the theorem's scale):
//   deep       number of observed arms with count > m (discarded included)
//   latest     max one-based discovery rank among deep arms
//   deep_late  deep arms discovered in the second half (rank > n/2)
// FIFO-local promotion keeps latest/n -> 0; global promotion keeps it near 1.
// B3 is outside the theorem's class (it recycles medians), so the policy-
// agnostic measure is the only one reported for it.
//
// Readouts on the same trajectory:
//   loss          1 - E[mu | data] of the Beta(1,1) recommendation over active
//                 arms, under the true Beta(1,prior_b) law (controlled readout)
//   optimal_loss  same expectation for the best active arm (posterior oracle)
//   regret        realized simple regret of the controlled recommendation
//   native_regret realized simple regret of the policy's own recommendation
#include "adaptive.hpp"
#include "baselines.hpp"
#include "environment.hpp"

#include <iomanip>
#include <iostream>
#include <memory>

using namespace bai;

std::unique_ptr<Policy> make(const std::string& method, int n,
                             const std::vector<int>& order) {
    if (method == "b3") {
        return std::make_unique<BoxThirding>(n, order);
    }
    if (method == "fixed_beta13" || method == "local_winner" || method == "ours") {
        return std::make_unique<Adaptive>(n, order, Options{}, method);
    }
    throw std::invalid_argument("Unknown method " + method);
}

void simulate(const Environment& env, int seed, int horizon,
              const std::string& method, double prior_b) {
    const int n_arms = static_cast<int>(env.order.size());
    auto policy = make(method, n_arms, env.order);
    std::vector<int> rank(n_arms, 0);
    int discoveries = 0;
    int deepest = 0;
    int next = 64;
    for (int t = 1; t <= horizon; ++t) {
        const int id = policy->action();
        const int count = policy->arms[id].count;
        if (!count) {
            rank[id] = ++discoveries;
        }
        policy->observe(id, env.reward(id, count));
        const Arm& arm = policy->arms[id];
        if (arm.count == arm.wins) {
            deepest = std::max(deepest, arm.count);
        }
        if (t != next) {
            continue;
        }
        next *= 2;
        const int level = static_cast<int>(std::floor(std::log2(t) * 8 / 35));
        const int m = 1 << level;
        int deep = 0;
        int latest = 0;
        int late = 0;
        for (int seen : policy->seen) {
            if (policy->arms[seen].count > m) {
                ++deep;
                latest = std::max(latest, rank[seen]);
                late += 2 * rank[seen] > discoveries;
            }
        }
        const int rec = policy->best(1, 1);
        const int oracle = policy->best(1, prior_b);
        const int native = policy->native();
        std::cout << seed << ',' << method << ',' << t << ',' << m << ','
                  << discoveries << ',' << deep << ',' << latest << ','
                  << late << ',' << deepest << ','
                  << 1 - policy->arms[rec].score(1, prior_b) << ','
                  << 1 - policy->arms[oracle].score(1, prior_b) << ','
                  << env.best - env.means[rec] << ','
                  << env.best - env.means[native] << '\n';
    }
}

int main(int argc, char** argv) {
    if (argc < 4 || argc > 6) {
        std::cerr << "usage: access first count horizon [law] [prior_b]\n";
        return 1;
    }
    const int first = std::stoi(argv[1]);
    const int count = std::stoi(argv[2]);
    const int horizon = std::stoi(argv[3]);
    const std::string law = argc > 4 ? argv[4] : "beta_1_3";
    const double prior_b = argc > 5 ? std::stod(argv[5]) : 3.0;
    std::cout << std::setprecision(17);
    for (int seed = first; seed < first + count; ++seed) {
        Environment env(2 * horizon, seed, law);
        for (const char* method : {"fixed_beta13", "local_winner", "b3", "ours"}) {
            simulate(env, seed, horizon, method, prior_b);
        }
    }
}
