#pragma once
// Method names shared by price.cpp and stress.cpp.
//   asa            default rule (lambda 1, gamma 2/3, eta 9/8, L0 8), learned
//   asa_noreserve  lambda = 0          asa_L<k>   switch depth k
//   asa_r<x>       lambda = x          asa_g<x>   gamma = x     asa_e<x>  eta = x
//   asa_known      true survival fractions (price.cpp only)
//   Suffixes combine: asa_g0.8_L1, asa_g0.8_known.
//   b3, prose_c<x>, bsh_half, uniform
//   halving        sequential halving that is TOLD the horizon: a reference,
//                  only its value at the final time is meaningful
#include "baselines.hpp"
#include "bsh_half.hpp"
#include "unitstep.hpp"

#include <memory>
#include <sstream>

namespace bai {

class Halving final : public Policy {
public:
    Halving(int n, const std::vector<int>& order, int horizon)
        : Policy(n, order), horizon_(horizon) {
        while ((2 << rounds_) * static_cast<long long>(rounds_ + 1) <= horizon) ++rounds_;
        pool_.resize(size_t{1} << rounds_);
        for (int& id : pool_) id = fresh();
    }
    int action() override { return pool_[pulls_ % pool_.size()]; }
    void observe(int id, int reward) override {
        Policy::observe(id, reward);
        const long long size = pool_.size();
        if (size == 1 || ++pulls_ < size * std::max(1LL, horizon_ / (size * rounds_))) return;
        std::stable_sort(pool_.begin(), pool_.end(), [&](int a, int b) {
            return arms[a].score(0, 0) > arms[b].score(0, 0); });
        pool_.resize(size / 2);
        pulls_ = 0;
    }
    int native() const override { return arms[pool_[0]].count ? pool_[0] : seen.front(); }

private:
    int horizon_, rounds_ = 1;
    long long pulls_ = 0;
    std::vector<int> pool_;
};

// Smallest posterior mean of the failure rate plus one posterior standard
// deviation, under Beta(1,1); smallest id among ties.
inline int cautious(const Policy& p) {
    int winner = none;
    double value = 9;
    for (int id : p.seen) {
        const Arm& a = p.arms[id];
        if (!a.active) continue;
        const double m = 1 - a.score(1, 1), s = m + std::sqrt(m * (1 - m) / (a.count + 3));
        if (s < value || (s == value && id < winner)) { value = s; winner = id; }
    }
    return winner;
}

inline std::unique_ptr<Policy> make_policy(const std::string& m, int horizon,
        const std::vector<int>& order, uint64_t seed, const std::vector<double>& moments = {}) {
    const int n = static_cast<int>(order.size());
    const auto starts = [&](const char* s) { return m.rfind(s, 0) == 0; };
    Options o;
    if (m == "asa" || starts("asa_")) {
        // Suffixes combine, e.g. asa_g0.8_L1; an unreadable one is an error.
        int depth = 8;
        bool learned = true;
        std::stringstream parts(m.substr(3));
        std::string part;
        std::getline(parts, part, '_');
        while (std::getline(parts, part, '_')) {
            if (part == "noreserve") { o.reserve = 0; continue; }
            if (part == "known") { learned = false; continue; }
            if (part.size() < 2) return nullptr;
            size_t used = 0;
            const double x = std::stod(part.substr(1), &used);
            if (used + 1 != part.size()) return nullptr;
            if (part[0] == 'L') depth = static_cast<int>(x);
            else if (part[0] == 'r') o.reserve = x;
            else if (part[0] == 'g') o.gamma = x;
            else if (part[0] == 'e') o.eta = x;
            else return nullptr;
        }
        if (!learned && moments.empty()) return nullptr;
        return std::make_unique<UnitStep>(n, order, o, learned,
            learned ? std::vector<double>{} : moments, depth, -1);
    }
    if (m == "b3") return std::make_unique<BoxThirding>(n, order);
    if (starts("prose_c")) {
        o.beta = std::stod(m.substr(7));
        return std::make_unique<Prose>(n, order, o);
    }
    if (m == "bsh_half") return std::make_unique<BracketHalf>(n, order, mix(seed ^ 0x84373ULL));
    if (m == "uniform") return std::make_unique<UniformSearch>(n, order);
    if (m == "halving") return std::make_unique<Halving>(n, order, horizon);
    return nullptr;
}

}  // namespace bai
