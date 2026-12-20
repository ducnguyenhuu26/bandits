#include "adaptive.hpp"
#include "environment.hpp"

#include <iomanip>
#include <iostream>

using namespace bai;

// Zero-based arm ids, one-based arrival and promotion ranks.
void simulate(const Environment& env, int seed, int horizon, bool local) {
    const int n = static_cast<int>(env.order.size());
    const std::string mode = local ? "local_winner" : "fixed_beta13";
    Adaptive policy(n, env.order, Options{}, mode);
    std::vector<int> rank(n);
    std::array<int, 29> starts{};
    std::array<int, 29> latest{};
    int deepest = 0;
    int next = 64;
    for (int t = 1; t <= horizon; ++t) {
        const int id = policy.action();
        const int count = policy.arms[id].count;
        if (!count) {
            rank[id] = policy.discoveries + 1;
        } else if ((count & (count - 1)) == 0) {
            const int level = static_cast<int>(std::log2(count));
            const int k = ++starts[level];
            latest[level] = std::max(latest[level], rank[id]);
            if (local && rank[id] > 2LL * count * k + 2LL * count - 1) {
                throw std::logic_error("FIFO lineage violation");
            }
        }
        policy.observe(id, env.reward(id, count));
        const Arm& arm = policy.arms[id];
        if (arm.count == arm.wins && (arm.count & (arm.count - 1)) == 0) {
            deepest = std::max(deepest, arm.count);
        }
        if (t != next) {
            continue;
        }
        next *= 2;
        const int rec = policy.best(1, 1);
        const int oracle = policy.best(1, 3);
        const int level = static_cast<int>(std::floor(std::log2(t) * 8 / 35));
        const int m = 1 << level;
        const double bound = 2.0 * m * starts[level] + 2 * m - 1;
        std::cout << seed << ',' << mode << ',' << t << ',' << m << ','
                  << starts[level] << ',' << policy.discoveries << ','
                  << latest[level] << ',' << bound << ',' << deepest << ','
                  << 1 - policy.arms[rec].score(1, 3) << ','
                  << 1 - policy.arms[oracle].score(1, 3) << ','
                  << env.best - env.means[rec] << '\n';
    }
}

int main(int argc, char** argv) {
    if (argc != 4) {
        return 1;
    }
    const int first = std::stoi(argv[1]);
    const int count = std::stoi(argv[2]);
    const int horizon = std::stoi(argv[3]);
    std::cout << std::setprecision(17);
    for (int seed = first; seed < first + count; ++seed) {
        Environment env(2 * horizon, seed, "beta_1_3");
        simulate(env, seed, horizon, false);
        simulate(env, seed, horizon, true);
    }
}
