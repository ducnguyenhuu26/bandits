// Sharp-constant diagnostic (docs/PAPER_PLAN.md, revision 1).
//
// Usage: constant <seed> <horizon> <b> <methods comma-separated>
// Law: Beta(1,b), unlimited reservoir (N = horizon + 1 >= T), means generated
// lazily from (seed, arm id), rewards keyed by (seed, arm id, pull index) as
// in environment.hpp. Discovery order is the arm id, which is exchangeable.
//
// Output per dyadic checkpoint t >= 64:
//   seed,method,t,n,depth,post_loss,ctrl_loss,regret_ctrl
// post_loss  1 - max active posterior mean under the true Beta(1,b) prior;
//            its expectation is 1 - J_t for the posterior readout.
// ctrl_loss  true posterior loss of the Beta(1,1) (controlled) recommendation.
// regret_ctrl realized 1 - mu of the controlled recommendation (endpoint loss).
// depth      largest observation count of any arm.
#include "adaptive.hpp"
#include "baselines.hpp"
#include "environment.hpp"
#include "unitstep.hpp"

#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>

using namespace bai;

struct Lazy {
    uint64_t mean_key;
    uint64_t reward_key;
    double b;

    double mean(int id) const {
        const double u = uniform(mean_key ^ static_cast<uint64_t>(id));
        return -std::expm1(std::log1p(-u) / b);
    }

    int reward(int id, int count) const {
        const uint64_t coordinate = (static_cast<uint64_t>(id) << 32) |
            static_cast<uint32_t>(count);
        return uniform(reward_key ^ coordinate) < mean(id);
    }
};

std::unique_ptr<Policy> make(const std::string& method, int n,
                             const std::vector<int>& order, double b, uint64_t seed) {
    const std::vector<Component> law{{1, 1, b}};
    // External baselines; BSH and PROSE are unverified ports (README.md).
    if (method == "prose") {
        return std::make_unique<Prose>(n, order, Options{});
    }
    if (method == "bsh") {
        return std::make_unique<BracketSH>(n, order, mix(seed ^ 0x84373ULL));
    }
    if (method == "b3") {
        return std::make_unique<BoxThirding>(n, order);
    }
    if (method == "dyadic_known") {
        return std::make_unique<Adaptive>(n, order, Options{}, "known_moments",
                                          moments(law));
    }
    if (method == "dyadic_learned") {
        return std::make_unique<Adaptive>(n, order, Options{}, "ours");
    }
    if (method == "dyadic_noreserve") {
        Options o;
        o.reserve = 0;
        return std::make_unique<Adaptive>(n, order, o, "known_moments", moments(law));
    }
    if (method == "unit_known") {
        return std::make_unique<UnitStep>(n, order, Options{}, false,
                                          beta_moments(1, b, 1 << 16));
    }
    if (method == "unit_learned") {
        return std::make_unique<UnitStep>(n, order, Options{}, true);
    }
    // hybrid_known_L / hybrid_learned_L[_tTHETA]: unit steps below depth L,
    // dyadic after; suffix _t50: reserve shape s_k^0.50; suffix _f: reserve
    // flat at L0^-eta below L0 and k^-eta beyond.
    // hybrid_known_1 is the dyadic rule without discards.
    for (const char* kind : {"hybrid_known_", "hybrid_learned_"}) {
        const std::string prefix(kind);
        if (method.rfind(prefix, 0) == 0) {
            std::string rest = method.substr(prefix.size());
            double theta = 0;
            if (rest.size() > 2 && rest.compare(rest.size() - 2, 2, "_f") == 0) {
                theta = -1;
                rest = rest.substr(0, rest.size() - 2);
            }
            const auto cut = rest.find("_t");
            if (cut != std::string::npos) {
                theta = std::stoi(rest.substr(cut + 2)) / 100.0;
                rest = rest.substr(0, cut);
            }
            const int depth = std::stoi(rest);
            const bool learned = prefix == "hybrid_learned_";
            return std::make_unique<UnitStep>(
                n, order, Options{}, learned,
                learned ? std::vector<double>{} : beta_moments(1, b, 1 << 16), depth,
                theta);
        }
    }
    throw std::invalid_argument("Unknown method " + method);
}

int main(int argc, char** argv) {
    if (argc != 5) {
        std::cerr << "usage: constant seed horizon b methods\n";
        return 1;
    }
    const uint64_t seed = std::stoull(argv[1]);
    const int horizon = std::stoi(argv[2]);
    const double b = std::stod(argv[3]);
    std::vector<std::string> methods;
    std::stringstream list(argv[4]);
    for (std::string item; std::getline(list, item, ',');) {
        methods.push_back(item);
    }
    const Lazy env{mix(seed ^ 0xcac374ULL), mix(seed ^ 0x98be31ULL), b};
    std::vector<int> order(horizon + 1);
    std::iota(order.begin(), order.end(), 0);
    std::cout << std::setprecision(17);
    for (const std::string& method : methods) {
        auto policy = make(method, horizon + 1, order, b, seed);
        int depth = 0;
        int discoveries = 0;
        int next = 64;
        for (int t = 1; t <= horizon; ++t) {
            const int id = policy->action();
            const int count = policy->arms[id].count;
            discoveries += count == 0;
            policy->observe(id, env.reward(id, count));
            depth = std::max(depth, count + 1);
            if (t != next) {
                continue;
            }
            next *= 2;
            const int post = policy->best(1, b);
            const int ctrl = policy->best(1, 1);
            std::cout << seed << ',' << method << ',' << t << ',' << discoveries << ','
                      << depth << ',' << 1 - policy->arms[post].score(1, b) << ','
                      << 1 - policy->arms[ctrl].score(1, b) << ','
                      << 1 - env.mean(ctrl) << '\n';
        }
    }
}
