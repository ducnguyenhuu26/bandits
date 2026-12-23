#pragma once
// Bracketing Sequential Halving with the elimination rule of the paper
// (Zhao et al. 2023, Algorithm 1): keep exactly ceil(|S|/2) arms per stage.
// Everything else equals BracketSH (baselines.hpp), the port of bsh.jl, which
// keeps all ties at the median. Ties here go to bracket order. See
// docs/BSH_PARITY.md.
#include "core.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <random>
#include <vector>

namespace bai {

class BracketHalf final : public Policy {
public:
    BracketHalf(int n, const std::vector<int>& order, uint64_t seed)
        : Policy(n, order), rng_(seed) {}

    int action() override {
        const size_t b = brackets_.size();
        if (static_cast<uint64_t>(time + 1) >= b * (uint64_t{1} << b)) {
            open_bracket();
        }
        const Bracket& k = brackets_[current_];
        return k.survivors[k.pulls % k.survivors.size()];
    }

    void observe(int id, int reward) override {
        Policy::observe(id, reward);
        Bracket& k = brackets_[current_];
        const uint64_t size = k.survivors.size();
        if (++k.pulls >= size * std::max(uint64_t{1}, k.budget / (size * k.stages))) {
            std::stable_sort(k.survivors.begin(), k.survivors.end(), [&](int a, int b) {
                return arms[a].score(0, 0) > arms[b].score(0, 0); });
            k.survivors.resize((size + 1) / 2);
            k.pulls = 0;
            if (k.survivors.size() == 1 || ++k.stage > k.stages) {
                k.incumbent = k.survivors.front();
                k.value = arms[k.incumbent].score(0, 0);
                k.budget *= 2;
                k.survivors = k.original;
                k.stage = 1;
            }
        }
        current_ = (current_ + 1) % brackets_.size();
    }

    int native() const override {
        double value = -1;
        int winner = seen.front();
        for (const Bracket& k : brackets_) {
            if (k.incumbent != none && k.value > value) {
                value = k.value;
                winner = k.incumbent;
            }
        }
        return winner;
    }

private:
    struct Bracket {
        std::vector<int> original, survivors;
        uint64_t budget = 0, pulls = 0;
        int stage = 1, stages = 1, incumbent = none;
        double value = -1;
    };

    void open_bracket() {
        Bracket k;
        const size_t n = arms.size();
        const size_t u = std::min(n, size_t{1} << (brackets_.size() + 1));
        k.original.resize(u);
        if (u == n) {
            std::iota(k.original.begin(), k.original.end(), 0);
        } else {
            std::uniform_int_distribution<int> draw(0, static_cast<int>(n) - 1);
            for (int& id : k.original) {
                id = draw(rng_);
            }
        }
        k.survivors = k.original;
        k.stages = std::max(1, static_cast<int>(std::ceil(std::log2(u))));
        k.budget = std::max(1, static_cast<int>(std::ceil(u * std::log2(u))));
        brackets_.push_back(std::move(k));
    }

    std::vector<Bracket> brackets_;
    size_t current_ = 0;
    std::mt19937_64 rng_;
};

}  // namespace bai
