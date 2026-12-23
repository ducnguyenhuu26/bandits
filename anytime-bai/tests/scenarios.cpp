// Scenarios with reservoirs that nobody designed (docs/SCENARIOS.md).
// Usage: scenarios <seed> <horizon> <problem> <methods comma-separated>
//   cartpole | mountaincar | acrobot   random policy search (control.hpp); the loss is
//        the failure rate of the recommended policy, from 4096 fresh episodes
//   beta_<b>        Beta(1,b) means; loss 1 - mean. Same arms as price.cpp
//   <path>.means    finite population in random order; loss = best mean - mean
// Methods: methods.hpp, and halving@<k>: sequential halving told the horizon 2^k,
//   run past it on its last arm.
// Output as stress.cpp: seed,method,t,n,depth, loss of ctrl, native, cautious, kl.
#include "control.hpp"
#include "environment.hpp"
#include "methods.hpp"

#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <unordered_map>

using namespace bai;

// Largest p with k KL(f/k, p) <= level, as in stress.cpp.
double kl_upper(double f, double k, double level) {
    const double x = f / k;
    if (f == 0) return -std::expm1(-level / k);
    double lo = x, hi = 1;
    for (int i = 0; i < 50; ++i) {
        const double p = (lo + hi) / 2;
        const double kl = x * std::log(x / p) + (x < 1 ? (1 - x) * std::log((1 - x) / (1 - p)) : 0);
        (k * kl <= level ? lo : hi) = p;
    }
    return lo;
}

int kl_best(const Policy& p, double level) {
    int winner = none;
    double value = 9;
    for (int id : p.seen) {
        const Arm& a = p.arms[id];
        const double fails = a.count - a.wins;
        if (!a.active || fails > value * a.count) continue;
        const double u = kl_upper(fails, a.count, level);
        if (u < value || (u == value && id < winner)) { value = u; winner = id; }
    }
    return winner;
}

int main(int argc, char** argv) {
    if (argc != 5) return 1;
    const uint64_t seed = std::stoull(argv[1]);
    const int horizon = std::stoi(argv[2]);
    const std::string kind = argv[3];
    const uint64_t key = mix(seed ^ 0xcac374ULL), reward_key = mix(seed ^ 0x98be31ULL),
                   test_key = mix(seed ^ 0x5ca1eULL);
    const auto episode_key = [](uint64_t k, int id, int j) {
        return mix(k ^ ((uint64_t(id) << 32) | uint32_t(j)));
    };
    int n = horizon + 1;
    std::function<bool(int, int)> pull;
    std::function<double(int)> loss;
    std::vector<double> means;
    const bool control = kind == "cartpole" || kind == "mountaincar" || kind == "acrobot";
    if (control) {
        pull = [&](int id, int j) {
            return episode(kind, random_policy(key ^ mix(id)), episode_key(reward_key, id, j));
        };
        loss = [&](int id) {
            const Weights w = random_policy(key ^ mix(id));
            int fails = 0;
            for (int j = 0; j < 4096; ++j) fails += !episode(kind, w, episode_key(test_key, id, j));
            return fails / 4096.;
        };
    } else {
        std::function<double(int)> mean;
        double top = 1;
        if (kind.rfind("beta_", 0) == 0) {
            const double b = std::stod(kind.substr(5));
            mean = [=](int id) { return -std::expm1(std::log1p(-uniform(key ^ uint64_t(id))) / b); };
        } else {
            std::ifstream file(kind);
            for (double x; file >> x;) means.push_back(x);
            if (means.empty() || int(means.size()) < horizon) return 2;  // the supply must last
            std::mt19937_64 rng(key);
            std::shuffle(means.begin(), means.end(), rng);
            top = *std::max_element(means.begin(), means.end());
            n = means.size();
            mean = [&](int id) { return means[id]; };
        }
        pull = [=](int id, int j) {
            return uniform(reward_key ^ ((uint64_t(id) << 32) | uint32_t(j))) < mean(id);
        };
        loss = [=](int id) { return top - mean(id); };
    }
    std::vector<int> order(n);
    std::iota(order.begin(), order.end(), 0);
    std::unordered_map<int, double> cache;
    const auto value = [&](int id) {
        const auto it = cache.find(id);
        return it != cache.end() ? it->second : cache[id] = loss(id);
    };
    std::cout << std::setprecision(17);
    std::stringstream list(argv[4]);
    for (std::string method; std::getline(list, method, ',');) {
        const auto p = method.rfind("halving@", 0) == 0
            ? make_policy("halving", 1 << std::stoi(method.substr(8)), order, seed)
            : make_policy(method, horizon, order, seed);
        if (!p) return 3;
        int depth = 0, found = 0, next = 64;
        for (int t = 1; t <= horizon; ++t) {
            const int id = p->action(), count = p->arms[id].count;
            found += count == 0;
            p->observe(id, pull(id, count));
            depth = std::max(depth, count + 1);
            if (t != next) continue;
            next *= 2;
            std::cout << seed << ',' << method << ',' << t << ',' << found << ',' << depth << ','
                      << value(p->best(1, 1)) << ',' << value(p->native()) << ','
                      << value(cautious(*p)) << ',' << value(kl_best(*p, std::log(t))) << '\n';
        }
    }
}
