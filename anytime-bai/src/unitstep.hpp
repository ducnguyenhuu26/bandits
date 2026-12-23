#pragma once

// Hybrid perfect-path policy (docs/PAPER_PLAN.md, revision 1, claim K2).
//
// Rows are indexed by the observation count k. Below the switch depth L0
// (a power of two) an extension pulls ONE more observation of the
// highest-success, oldest arm in row k, which enters row k + 1. From L0 on,
// an extension commits k pulls and the arm enters row 2k (dyadic, as in
// METHOD.md). No arm is discarded: unextended arms stay in their row and
// remain recommendable. L0 = 1 is dyadic without discards; L0 = infinity is
// the pure unit-step rule.
//
// After discovery n, sweep rows bottom up and raise the cumulative number of
// extensions from row k to
//     target_k = min(incoming_k, floor(n s_k + lambda n^gamma / k^eta)),
// incoming_1 = n and incoming_k = P_(parent). Cost per discovery tends to
//     sum_(k<L0) s_k + sum_(dyadic m >= L0) m s_m,
// which approaches E[1/(1-mu)] (3/2 for Beta(1,3)) as L0 grows, against
// 1 + sum_dyadic m s_m = 1.636 for the paired dyadic rule.
//
// Why not pure unit steps: a near-best arm must climb to depth ~ n^(2/5).
// Every unit step waits for a fresh service slot, about n^(1/3) k^eta sweeps
// at deep rows, and the sum over n^(2/5) rows exceeds n. Dyadic rows need
// only log n such waits. The dev run (results/constant_dev_b3) confirmed the
// pure unit rule is about twice as bad as dyadic at T = 2^18.
//
// s_k: known moments of the true law, or the learned smoothed product of
// conditional perfect-path frequencies (unit-step analogue of METHOD.md),
//     sHat_1 = (X + .5)/(n + 1),  sHat_next = sHat_k (A_next + .5)/(B_k + 1),
// read with the counters at the moment the row is visited.

#include "core.hpp"

namespace bai {

class UnitStep final : public Policy {
public:
    UnitStep(int n, const std::vector<int>& order, Options options, bool learned,
             std::vector<double> moments = {}, int switch_depth = 1 << 30,
             double theta = 0)
        : Policy(n, order), options_(options), learned_(learned),
          moments_(std::move(moments)), switch_(switch_depth), theta_(theta) {
        if (!learned_ && moments_.empty()) {
            throw std::invalid_argument("UnitStep needs moments when not learned");
        }
        if (switch_ < 1 || (switch_ & (switch_ - 1)) != 0) {
            throw std::invalid_argument("switch depth must be a power of two");
        }
        rows_.resize(3);
    }

    int action() override {
        if (pending_ != none) {
            return pending_;
        }
        while (sweeping_) {
            ensure(next(k_));
            Row& row = rows_[k_];
            const long long incoming = k_ == 1 ? discoveries_ : rows_[prev(k_)].promotions;
            if (incoming == 0) {
                break;
            }
            if (!target_ready_) {
                survival_ = k_ == 1 ? first_survival()
                                    : survival_ * conditional(prev(k_));
                const double moment = learned_ ? survival_ : known(k_);
                const double raw = discoveries_ * moment +
                    options_.reserve * reserve_mass_ * shape(k_, moment);
                row.target = std::max(row.promotions, std::min(
                    incoming, static_cast<long long>(std::floor(raw))));
                target_ready_ = true;
            }
            if (row.promotions < row.target && row.size > 0) {
                pending_ = row.pop_best();
                started_perfect_ = arms[pending_].wins == k_;
                remaining_ = next(k_) - k_;
                return pending_;
            }
            k_ = next(k_);
            target_ready_ = false;
        }
        sweeping_ = false;
        return fresh();
    }

    void observe(int id, int reward) override {
        const int before = arms.at(id).count;
        Policy::observe(id, reward);
        if (before == 0) {
            ++discoveries_;
            first_successes_ += reward;
            rows_[1].insert(id, reward);
            reserve_mass_ = std::pow(static_cast<double>(discoveries_), options_.gamma);
            k_ = 1;
            target_ready_ = false;
            sweeping_ = true;
            return;
        }
        if (id != pending_) {
            throw std::logic_error("UnitStep: unexpected arm");
        }
        if (--remaining_ > 0) {
            return;
        }
        const int count = arms[id].count;
        Row& row = rows_[k_];
        ++row.promotions;
        if (started_perfect_) {
            ++row.starts_perfect;
            row.finishes_perfect += arms[id].wins == count;
        }
        ensure(count);
        rows_[count].insert(id, arms[id].wins);
        pending_ = none;
    }

private:
    struct Row {
        std::map<int, std::deque<int>> bins;
        long long size = 0;
        long long promotions = 0;
        long long target = 0;
        long long starts_perfect = 0;
        long long finishes_perfect = 0;

        void insert(int id, int wins) {
            bins[wins].push_back(id);
            ++size;
        }

        int pop_best() {
            auto it = std::prev(bins.end());
            const int id = it->second.front();
            it->second.pop_front();
            if (it->second.empty()) {
                bins.erase(it);
            }
            --size;
            return id;
        }
    };

    int next(int k) const { return k < switch_ ? k + 1 : 2 * k; }
    int prev(int k) const { return k <= switch_ ? k - 1 : k / 2; }

    void ensure(int k) {
        if (k >= static_cast<int>(rows_.size())) {
            rows_.resize(k + 1);
        }
    }

    // Reserve shape r_k. theta = 0: k^-eta (METHOD.md, tuned for beta = 3).
    // theta < 0: flat at L0^-eta below L0, k^-eta beyond (preferred).
    // theta > 0: s_k^theta, using the same (known or learned) moment as the
    // target. Non-starvation needs r_k/r_parent > s_k/s_parent, which s^theta
    // satisfies for every row and every beta > 1 (docs/AUDIT_K1_K2.md 2.2);
    // the dyadic reserve cost converges iff theta > 1/beta.
    double shape(int k, double moment) const {
        if (theta_ < 0) {
            // Flat below the switch depth, k^-eta from it on (continuous at
            // L0). Unit-row ratio 1 > s_k/s_(k-1) for every beta; dyadic rows
            // need rho_m 2^eta < 1 only for m >= L0.
            return 1.0 / std::pow(std::max(k, switch_), options_.eta);
        }
        if (theta_ == 0) {
            return 1.0 / std::pow(k, options_.eta);
        }
        return std::pow(std::max(moment, 1e-300), theta_);
    }

    double first_survival() const {
        return (first_successes_ + options_.smoothing) / (discoveries_ + 1.0);
    }

    double conditional(int k) const {
        const Row& row = rows_[k];
        return (row.finishes_perfect + options_.smoothing) / (row.starts_perfect + 1.0);
    }

    double known(int k) const {
        return k < static_cast<int>(moments_.size()) ? moments_[k] : 0.0;
    }

    Options options_;
    bool learned_;
    std::vector<double> moments_;  // moments_[k] = E[mu^k], k >= 0
    int switch_;
    double theta_;
    std::vector<Row> rows_;        // rows_[k] holds arms with exactly k pulls
    long long discoveries_ = 0;
    long long first_successes_ = 0;
    double reserve_mass_ = 0;
    double survival_ = 0;
    int k_ = 1;
    bool sweeping_ = false;
    bool target_ready_ = false;
    bool started_perfect_ = false;
    int pending_ = none;
    int remaining_ = 0;
};

// E[mu^k] for k = 0..depth under Beta(a,b).
inline std::vector<double> beta_moments(double a, double b, int depth) {
    std::vector<double> result(depth + 1);
    for (int k = 0; k <= depth; ++k) {
        result[k] = std::exp(std::lgamma(a + k) - std::lgamma(a) +
                             std::lgamma(a + b) - std::lgamma(a + b + k));
    }
    return result;
}

}  // namespace bai
