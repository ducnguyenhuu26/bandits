// PROSE trace for prose_parity.py: "O order..." then "arm reward native" lines.
//   prose_trace <seed> <n> <horizon> <b>    (random discovery permutation)
#include "baselines.hpp"
#include "environment.hpp"
#include <iomanip>
#include <iostream>
using namespace bai;
int main(int, char** argv) {
    const uint64_t seed = std::stoull(argv[1]);
    const int n = std::stoi(argv[2]), horizon = std::stoi(argv[3]);
    const double b = std::stod(argv[4]);
    std::vector<int> order(n);
    std::iota(order.begin(), order.end(), 0);
    std::mt19937_64 rng(mix(seed ^ 0x51f0aULL));
    std::shuffle(order.begin(), order.end(), rng);
    std::cout << std::setprecision(17) << 'O';
    for (int id : order) std::cout << ' ' << id;
    std::cout << "\nM";
    const uint64_t mk = mix(seed ^ 0xcac374ULL), rk = mix(seed ^ 0x98be31ULL);
    const auto mean = [&](int id) {
        return -std::expm1(std::log1p(-uniform(mk ^ uint64_t(id))) / b);
    };
    for (int id = 0; id < n; ++id) std::cout << ' ' << mean(id);
    std::cout << '\n';
    Prose p(n, order, Options{});
    for (int t = 1; t <= horizon; ++t) {
        const int id = p.action(), c = p.arms[id].count;
        const int r = uniform(rk ^ ((uint64_t(id) << 32) | uint32_t(c))) < mean(id);
        p.observe(id, r);
        std::cout << id << ' ' << r << ' ' << p.native() << '\n';
    }
}
