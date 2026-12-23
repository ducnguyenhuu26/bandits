// BSH parity trace and tie-breaking sensitivity. See bsh_parity.py.
//   bsh_parity trace <seed> <n> <horizon> <b>
//     "B id..." when a bracket opens, then "S t arm reward native" per pull.
//   bsh_parity sens <seed> <horizon> <b>
//     variant,t,discoveries,post_loss,native_regret,completions,mean_final
// The class under test is the frozen one; its private state is only read.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#define private public
#include "baselines.hpp"
#undef private
#include "environment.hpp"

using namespace bai;

struct Lazy {
    uint64_t mean_key, reward_key;
    double b;
    double mean(int id) const {
        return -std::expm1(std::log1p(-uniform(mean_key ^ uint64_t(id))) / b);
    }
    int reward(int id, int count) const {
        return uniform(reward_key ^ ((uint64_t(id) << 32) | uint32_t(count))) < mean(id);
    }
};

int main(int argc, char** argv) {
    const std::string mode = argv[1];
    const uint64_t seed = std::stoull(argv[2]);
    const bool trace = mode == "trace";
    const int horizon = std::stoi(argv[trace ? 4 : 3]);
    const int n = trace ? std::stoi(argv[3]) : horizon + 1;
    const double b = std::stod(argv[trace ? 5 : 4]);
    const Lazy env{mix(seed ^ 0xcac374ULL), mix(seed ^ 0x98be31ULL), b};
    std::vector<int> order(n);
    std::iota(order.begin(), order.end(), 0);
    std::cout << std::setprecision(17);
    if (trace) {
        BracketSH p(n, order, mix(seed ^ 0x84373ULL));
        size_t known = 0;
        for (int t = 1; t <= horizon; ++t) {
            const int id = p.action();
            if (p.brackets_.size() > known) {
                std::cout << 'B';
                for (int x : p.brackets_[known].original) std::cout << ' ' << x;
                std::cout << '\n';
                ++known;
            }
            const int r = env.reward(id, p.arms[id].count);
            p.observe(id, r);
            std::cout << "S " << t << ' ' << id << ' ' << r << ' ' << p.native() << '\n';
        }
        return 0;
    }
    // "median": frozen rule (ties at the median all survive, as in bsh.jl).
    // "half": keep exactly the best ceil(s/2), ties broken by bracket order.
    for (const bool half : {false, true}) {
        BracketSH p(n, order, mix(seed ^ 0x84373ULL));
        long long completions = 0, final_size = 0;
        int found = 0, next = 1 << 10;
        for (int t = 1; t <= horizon; ++t) {
            const int id = p.action();
            const int c = p.arms[id].count;
            found += c == 0;
            const int r = env.reward(id, c);
            auto& k = p.brackets_[p.current_];
            const bool stage_end = k.pulls + 1 >= BracketSH::stage_length(k);
            const auto before = k.survivors;
            const uint64_t budget = k.budget;
            const auto slot = p.current_;
            if (half && stage_end && before.size() > 1) {
                // Same bookkeeping as BracketSH::observe with another elimination.
                p.Policy::observe(id, r);
                auto keep = before;
                std::stable_sort(keep.begin(), keep.end(), [&](int x, int y) {
                    return p.arms[x].score(0, 0) > p.arms[y].score(0, 0); });
                keep.resize((before.size() + 1) / 2);
                k.survivors = keep;
                k.pulls = 0;
                ++k.stage;
                if (keep.size() == 1 || k.stage > k.stages) {
                    final_size += keep.size(); ++completions;
                    k.incumbent = keep.front();
                    k.value = p.arms[k.incumbent].score(0, 0);
                    k.budget *= 2;
                    k.survivors = k.original;
                    k.stage = 1;
                }
                p.current_ = (p.current_ + 1) % p.brackets_.size();
            } else {
                p.observe(id, r);
                auto& after = p.brackets_[slot];
                if (after.budget != budget) {  // a run completed: recount survivors
                    std::vector<double> v;
                    for (int x : before) v.push_back(p.arms[x].score(0, 0));
                    std::sort(v.begin(), v.end());
                    const size_t m = v.size() / 2;
                    const double med = v.size() % 2 ? v[m] : (v[m - 1] + v[m]) / 2;
                    final_size += std::count_if(v.begin(), v.end(),
                                                [&](double x) { return x >= med; });
                    ++completions;
                }
            }
            if (t != next) continue;
            next *= 2;
            std::cout << seed << ',' << (half ? "half" : "median") << ',' << t << ','
                      << found << ',' << 1 - p.arms[p.best(1, b)].score(1, b) << ','
                      << 1 - env.mean(p.native()) << ',' << completions << ','
                      << double(final_size) / std::max(1LL, completions) << '\n';
        }
    }
}
