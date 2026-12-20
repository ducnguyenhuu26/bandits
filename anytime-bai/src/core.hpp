#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <deque>
#include <limits>
#include <map>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace bai {

constexpr int none = -1;

inline uint64_t mix(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

inline double uniform(uint64_t key) {
    return static_cast<double>(mix(key) >> 11) * 0x1.0p-53;
}

struct Arm {
    int count = 0;
    int wins = 0;
    bool active = false;

    double score(double a, double b) const {
        return (wins + a) / (count + a + b);
    }
};

// A readout-only estimate. Each arm contributes at most one first/second pair.
// Freeze on discoveries, including the latest first observation.
struct PairPrior {
    int successes = 0;
    int trials = 0;
    int repeats = 0;
    double a = 1;
    double b = 1;

    void update(const Arm& before, int reward, int discoveries) {
        if (before.count == 1 && before.wins == 1) {
            ++trials;
            repeats += reward;
        }
        if (before.count != 0) {
            return;
        }
        successes += reward;
        const double u = (successes + 0.5) / (discoveries + 1);
        const double rho = (repeats + 0.5) / (trials + 1);
        const double variance = u * rho - u * u;
        if (trials == 0 || variance <= 0) {
            a = 1;
            b = 1;
            return;
        }
        const double k = std::clamp(u * (1 - u) / variance - 1, 0.001, 10000.0);
        a = u * k;
        b = (1 - u) * k;
    }
};

struct Options {
    double reserve = 1.0;
    double gamma = 2.0 / 3.0;
    double eta = 1.125;
    int cap = 3;
    double smoothing = 0.5;
    double beta = 10.0;
    double prose_gamma = 0.0;
};

class Policy {
public:
    explicit Policy(int n, const std::vector<int>& order)
        : arms(n), order_(order) {}

    virtual ~Policy() = default;
    virtual int action() = 0;
    virtual int native() const { return best(1, 1); }

    virtual void observe(int id, int reward) {
        Arm& arm = arms.at(id);
        if (arm.count == 0) {
            seen.push_back(id);
        }
        ++arm.count;
        arm.wins += reward;
        arm.active = true;
        ++time;
    }

    int best(double a, double b, bool all = false) const {
        int winner = none;
        double value = -1.0;
        for (int id : seen) {
            const Arm& arm = arms[id];
            if (!all && !arm.active) {
                continue;
            }
            const double score = arm.score(a, b);
            if (score > value || (score == value && id < winner)) {
                winner = id;
                value = score;
            }
        }
        return winner;
    }

    virtual std::string levels() const { return ""; }

    std::vector<Arm> arms;
    std::vector<int> seen;
    int time = 0;

protected:
    int fresh() {
        if (next_ >= order_.size()) {
            throw std::logic_error("Unseen reservoir exhausted");
        }
        return order_[next_++];
    }

    const std::vector<int>& order_;
    size_t next_ = 0;
};

class UniformSearch final : public Policy {
public:
    using Policy::Policy;

    int action() override { return fresh(); }
    int native() const override {
        // Discovery order is a random permutation independent of true means.
        // Keeping the first maximizer implements a fair, checkpoint-pure tie.
        int winner = none;
        double value = -1.0;
        for (int id : seen) {
            const double score = arms[id].score(0, 0);
            if (score > value) {
                winner = id;
                value = score;
            }
        }
        return winner;
    }
};

}  // namespace bai

