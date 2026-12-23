// Price-of-discovery experiment (docs/EXPERIMENT_SCENARIOS.md, S2).
// Usage: price <seed> <horizon> <b> <w> <q> <methods comma-separated>
// Reservoir: Beta(1,b) with probability w, a point mass at q otherwise, so
// c = w and the price is w b/(b-1) + (1-w)/(1-q). Keys match constant.cpp:
// w = 1 reproduces its environment, and all q share the same good arms.
// Output per dyadic checkpoint t >= 64:
//   seed,method,t,n,depth,post_loss,ctrl_loss,native_loss,regret_ctrl,cautious_loss
// *_loss: expected 1 - mu under the true reservoir given the observations, for
// the arm chosen by the true posterior mean, by Beta(1,1), by the method
// itself, by Beta(1,1) mean plus one standard deviation.
#include "environment.hpp"
#include "methods.hpp"

#include <iomanip>
#include <iostream>
#include <sstream>

using namespace bai;

int main(int argc, char** argv) {
    if (argc != 7) return 1;
    const uint64_t seed = std::stoull(argv[1]);
    const int horizon = std::stoi(argv[2]);
    const double b = std::stod(argv[3]), w = std::stod(argv[4]), q = std::stod(argv[5]);
    if (!(b > 0 && w > 0 && w <= 1 && q >= 0 && q < 1)) return 2;
    const uint64_t mean_key = mix(seed ^ 0xcac374ULL), reward_key = mix(seed ^ 0x98be31ULL),
                   part_key = mix(seed ^ 0x7a11dULL);
    const auto mean = [&](int id) {
        if (w < 1 && uniform(part_key ^ uint64_t(id)) >= w) return q;
        return -std::expm1(std::log1p(-uniform(mean_key ^ uint64_t(id))) / b);
    };
    const auto loss = [&](const Arm& a) {
        const double fails = a.count - a.wins, beta = a.score(1, b);
        if (w == 1 || (q == 0 && a.wins > 0)) return 1 - beta;
        const double good = std::log(w) + std::lgamma(1.0 + a.wins) + std::lgamma(b + fails)
            - std::lgamma(1 + b + a.count) + std::log(b);
        const double rest = std::log(1 - w) + (a.wins ? a.wins * std::log(q) : 0.0)
            + fails * std::log1p(-q);
        const double p = 1 / (1 + std::exp(rest - good));
        return p * (1 - beta) + (1 - p) * (1 - q);
    };
    std::vector<int> order(horizon + 1);
    std::iota(order.begin(), order.end(), 0);
    std::cout << std::setprecision(17);
    std::stringstream list(argv[6]);
    for (std::string method; std::getline(list, method, ',');) {
        std::vector<double> s;
        if (method.rfind("asa_", 0) == 0 && method.find("_known") != std::string::npos) {
            s = beta_moments(1, b, 1 << 16);
            for (size_t k = 1; k < s.size(); ++k) s[k] = w * s[k] + (1 - w) * std::pow(q, k);
        }
        const auto p = make_policy(method, horizon, order, seed, s);
        if (!p) return 3;
        int depth = 0, found = 0, next = 64;
        for (int t = 1; t <= horizon; ++t) {
            const int id = p->action(), count = p->arms[id].count;
            found += count == 0;
            p->observe(id, uniform(reward_key ^ ((uint64_t(id) << 32) | uint32_t(count))) < mean(id));
            depth = std::max(depth, count + 1);
            if (t != next) continue;
            next *= 2;
            double post = 2;
            for (int i : p->seen) if (p->arms[i].active) post = std::min(post, loss(p->arms[i]));
            const int ctrl = p->best(1, 1);
            std::cout << seed << ',' << method << ',' << t << ',' << found << ',' << depth << ','
                      << post << ',' << loss(p->arms[ctrl]) << ',' << loss(p->arms[p->native()])
                      << ',' << 1 - mean(ctrl) << ',' << loss(p->arms[cautious(*p)]) << '\n';
        }
    }
}
