// Reservoirs outside the assumptions (docs/EXPERIMENT_SCENARIOS.md, S6).
// Usage: stress <seed> <horizon> <reservoir> <methods comma-separated>
//   scaled_<u>  mean = u X, X ~ Beta(1,3): best mean u < 1
//   beta_<b>    Beta(1,b): the assumptions hold for b > 1 (same arms as price.cpp)
//   uniform     beta_1: infinite price of discovery
//   mixture     .95 Beta(1,5) + .05 Beta(5,2): satisfies the tail with beta = 2
// Output per dyadic t >= 64: seed,method,t,n,depth,gap_ctrl,gap_native,gap_cautious,gap_kl, where
// gap = best possible mean minus the TRUE mean of the recommended arm.
// gap_kl recommends the smallest Bernoulli KL upper bound of the failure rate at
// level log t: the largest p with k KL(f/k, p) <= log t.
#include "environment.hpp"
#include "methods.hpp"

#include <iomanip>
#include <iostream>
#include <sstream>

using namespace bai;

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
        if (!a.active || fails > value * a.count) continue;  // the bound is at least f/k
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
    const double top = kind.rfind("scaled_", 0) == 0 ? std::stod(kind.substr(7)) : 1;
    const double b = kind == "uniform" ? 1 : kind.rfind("beta_", 0) == 0 ? std::stod(kind.substr(5)) : 0;
    if (top == 1 && b <= 0 && kind != "mixture") return 2;
    const uint64_t key = mix(seed ^ 0xcac374ULL), part = mix(seed ^ 0x7a11dULL),
                   reward_key = mix(seed ^ 0x98be31ULL);
    const auto mean = [&](int id) {
        const double u = uniform(key ^ uint64_t(id));
        if (b == 1) return u;
        if (b > 0) return -std::expm1(std::log1p(-u) / b);
        if (top < 1) return -top * std::expm1(std::log1p(-u) / 3);
        if (uniform(part ^ uint64_t(id)) < .95) return -std::expm1(std::log1p(-u) / 5);
        double v[6];  // Beta(5,2) is the fifth smallest of six uniforms
        for (int i = 0; i < 6; ++i) v[i] = uniform(mix(key + i + 1) ^ uint64_t(id));
        std::sort(v, v + 6);
        return v[4];
    };
    std::vector<int> order(horizon + 1);
    std::iota(order.begin(), order.end(), 0);
    std::cout << std::setprecision(17);
    std::stringstream list(argv[4]);
    for (std::string method; std::getline(list, method, ',');) {
        const auto p = make_policy(method, horizon, order, seed);
        if (!p) return 3;
        int depth = 0, found = 0, next = 64;
        for (int t = 1; t <= horizon; ++t) {
            const int id = p->action(), count = p->arms[id].count;
            found += count == 0;
            p->observe(id, uniform(reward_key ^ ((uint64_t(id) << 32) | uint32_t(count))) < mean(id));
            depth = std::max(depth, count + 1);
            if (t != next) continue;
            next *= 2;
            std::cout << seed << ',' << method << ',' << t << ',' << found << ',' << depth << ','
                      << top - mean(p->best(1, 1)) << ',' << top - mean(p->native())
                      << ',' << top - mean(cautious(*p))
                      << ',' << top - mean(kl_best(*p, std::log(t))) << '\n';
        }
    }
}
