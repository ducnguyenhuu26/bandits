// Post hoc external-baseline runs on the environment of constant.cpp.
// Usage and output match constant.cpp plus a last column native_regret:
//   external <seed> <horizon> <b> <methods>
// bsh_half: paper elimination rule. bsh: port of bsh.jl. prose: port, arm id =
// discovery order as in constant.cpp. prose_perm: discovery order is a random
// permutation of the ids, so id tie-breaks do not favour older arms.
// prose_c<x>: prose with confidence constant beta = x (upstream 10).
#include "baselines.hpp"
#include "bsh_half.hpp"
#include "environment.hpp"

#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>

using namespace bai;

int main(int argc, char** argv) {
    if (argc != 5) return 1;
    const uint64_t seed = std::stoull(argv[1]);
    const int horizon = std::stoi(argv[2]);
    const double b = std::stod(argv[3]);
    const uint64_t mean_key = mix(seed ^ 0xcac374ULL), reward_key = mix(seed ^ 0x98be31ULL);
    const auto mean = [&](int id) {
        return -std::expm1(std::log1p(-uniform(mean_key ^ uint64_t(id))) / b);
    };
    std::cout << std::setprecision(17);
    std::stringstream list(argv[4]);
    for (std::string method; std::getline(list, method, ',');) {
        // PROSE discovers a schedule-determined ~14% of 2^22 pulls, so a
        // reservoir of T/4 is never exhausted and acts as an unlimited one
        // (checked below); only memory changes.
        const bool small = method.rfind("prose", 0) == 0 && method != "prose_perm";
        const int n = small ? std::max(1024, horizon / 4) : horizon + 1;
        std::vector<int> order(n);
        std::iota(order.begin(), order.end(), 0);
        std::unique_ptr<Policy> p;
        const uint64_t draw = mix(seed ^ 0x84373ULL);
        if (method == "prose_perm") {
            std::mt19937_64 rng(mix(seed ^ 0x51f0aULL));
            std::shuffle(order.begin(), order.end(), rng);
        }
        if (method == "bsh_half") p = std::make_unique<BracketHalf>(n, order, draw);
        else if (method == "bsh") p = std::make_unique<BracketSH>(n, order, draw);
        else {
            Options o;
            if (method.rfind("prose_c", 0) == 0) o.beta = std::stod(method.substr(7));
            else if (method != "prose" && method != "prose_perm") return 2;
            p = std::make_unique<Prose>(n, order, o);
        }
        int depth = 0, found = 0, next = 64;
        for (int t = 1; t <= horizon; ++t) {
            const int id = p->action();
            const int count = p->arms[id].count;
            found += count == 0;
            p->observe(id, uniform(reward_key ^ ((uint64_t(id) << 32) | uint32_t(count))) < mean(id));
            depth = std::max(depth, count + 1);
            if (small && found >= n) throw std::runtime_error("reservoir exhausted");
            if (t != next) continue;
            next *= 2;
            const int post = p->best(1, b), ctrl = p->best(1, 1);
            std::cout << seed << ',' << method << ',' << t << ',' << found << ',' << depth
                      << ',' << 1 - p->arms[post].score(1, b) << ','
                      << 1 - p->arms[ctrl].score(1, b) << ',' << 1 - mean(ctrl) << ','
                      << 1 - mean(p->native()) << '\n';
        }
    }
}
