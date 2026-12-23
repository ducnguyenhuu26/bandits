#pragma once
// Baselines added on 2026-12-23 (docs/MORE_BASELINES.md); methods.hpp stays untouched.
//   asha<eta>                 sequential ASHA, r = 1, no largest resource (Li et al. 2020, Alg. 2)
//   doubling                  successive halving restarted on new arms with twice the budget
//   siri_<beta>_<A>_<C>@<k>   SiRI told beta and T = 2^k (Carpentier & Valko 2015, Alg. 1)
//   bsiri_...                 its Bernstein version for best mean one (Alg. 2)
#include "methods.hpp"

#include <queue>
#include <set>

namespace bai {

class Asha final : public Policy {
public:
    Asha(int n, const std::vector<int>& order, int eta) : Policy(n, order), eta_(eta) {}

    int action() override {
        if (left_ > 0) return id_;
        for (int k = static_cast<int>(rungs_.size()) - 1; k >= 0; --k) {
            if (rungs_[k].ready.empty()) continue;
            id_ = rungs_[k].ready.begin()->second;
            rungs_[k].ready.erase(rungs_[k].ready.begin());
            level_ = k + 1;
            left_ = cost(level_) - cost(k);
            return id_;
        }
        id_ = fresh();
        level_ = 0;
        left_ = 1;
        return id_;
    }

    void observe(int id, int reward) override {
        Policy::observe(id, reward);
        if (--left_) return;
        if (level_ == static_cast<int>(rungs_.size())) rungs_.emplace_back();
        Rung& r = rungs_[level_];
        const Key x{-arms[id].score(0, 0), id};  // best first, smallest id among ties
        const size_t k = (r.top.size() + r.rest.size() + 1) / eta_;
        r.rest.insert(x);
        r.waiting.insert(id);
        if (!r.top.empty() && *r.rest.begin() < *r.top.rbegin()) {
            const Key in = *r.rest.begin(), out = *r.top.rbegin();
            r.demote(out);
            r.promote(in);
        }
        while (r.top.size() < k) r.promote(*r.rest.begin());
        // Promotion from a rung is final, so an arm is waiting until it is chosen.
    }

    int native() const override {  // best of the highest rung
        for (auto r = rungs_.rbegin(); r != rungs_.rend(); ++r) {
            if (!r->top.empty()) return r->top.begin()->second;
            if (!r->rest.empty()) return r->rest.begin()->second;
        }
        return seen.front();
    }

private:
    using Key = std::pair<double, int>;
    struct Rung {
        std::set<Key> top, rest, ready;
        std::set<int> waiting;  // arms of this rung that were not promoted yet
        void promote(Key x) {
            rest.erase(x);
            top.insert(x);
            if (waiting.count(x.second)) ready.insert(x);
        }
        void demote(Key x) {
            top.erase(x);
            rest.insert(x);
            if (!ready.erase(x)) waiting.erase(x.second);
        }
    };
    int cost(int k) const {
        int c = 1;
        while (k--) c *= eta_;
        return c;
    }
    int eta_, id_ = none, level_ = 0, left_ = 0;
    std::vector<Rung> rungs_;
};

class Doubling final : public Policy {
public:
    using Policy::Policy;

    int action() override {
        if (pool_.empty()) {
            budget_ *= 2;
            rounds_ = 1;
            while ((2LL << rounds_) * (rounds_ + 1) <= budget_) ++rounds_;
            pool_.resize(size_t{1} << rounds_);
            for (int& id : pool_) id = fresh();
            pulls_ = 0;
        }
        return pool_[pulls_ % pool_.size()];
    }

    void observe(int id, int reward) override {
        Policy::observe(id, reward);
        const long long size = pool_.size();
        if (++pulls_ < size * std::max(1LL, budget_ / (size * rounds_))) return;
        std::stable_sort(pool_.begin(), pool_.end(), [&](int a, int b) {
            return arms[a].score(0, 0) > arms[b].score(0, 0); });
        pool_.resize(size / 2);
        pulls_ = 0;
        if (pool_.size() == 1) {
            winner_ = pool_[0];
            pool_.clear();
        }
    }

    int native() const override { return winner_ == none ? best(1, 1) : winner_; }

private:
    long long budget_ = 1, pulls_ = 0;
    int rounds_ = 1, winner_ = none;
    std::vector<int> pool_;
};

class Siri final : public Policy {
public:
    Siri(int n, const std::vector<int>& order, double beta, double A, double C, int horizon,
         bool bernstein)
        : Policy(n, order), C_(C), bernstein_(bernstein) {
        const double b = std::min(beta, 2.0), l = std::log(horizon);
        const double a = beta < 2 ? A : beta == 2 ? A / (l * l) : A / l;
        double k = a * std::pow(horizon, (bernstein ? beta : b) / 2);
        if (bernstein) k = std::min(k, horizon / l);
        size_ = std::max(1, static_cast<int>(std::ceil(std::min(k, double(horizon)))));
        numerator_ = std::pow(2.0, 2 * std::floor(std::log2(size_)) / b) / .01;  // delta = 0.01
    }

    int action() override {
        if (left_ > 0) return id_;
        if (static_cast<int>(seen.size()) < size_) {
            id_ = fresh();
            left_ = 1;
        } else {
            id_ = -queue_.top().second;
            queue_.pop();
            left_ = arms[id_].count;
        }
        return id_;
    }

    void observe(int id, int reward) override {
        Policy::observe(id, reward);
        if (most_ == none || arms[id].count > arms[most_].count) most_ = id;
        if (--left_) return;
        const double t = arms[id].count, m = arms[id].score(0, 0);
        const double l = C_ / t * std::max(0.0, std::log(numerator_ / t));
        queue_.push({bernstein_ ? m + 2 * std::sqrt(m * (1 - m) * l) + 4 * l
                                : m + 2 * std::sqrt(l) + 2 * l, -id});
    }

    int native() const override { return most_; }  // most pulled arm

private:
    double C_, numerator_ = 1;
    bool bernstein_;
    int size_ = 1, id_ = none, left_ = 0, most_ = none;
    std::priority_queue<std::pair<double, int>> queue_;
};

inline std::unique_ptr<Policy> make_more(const std::string& m, int horizon,
        const std::vector<int>& order, uint64_t seed) {
    const int n = static_cast<int>(order.size());
    if (m.rfind("asha", 0) == 0) return std::make_unique<Asha>(n, order, std::stoi(m.substr(4)));
    if (m == "doubling") return std::make_unique<Doubling>(n, order);
    if (m.rfind("siri_", 0) == 0 || m.rfind("bsiri_", 0) == 0) {
        double beta, A, C;
        int k;
        if (std::sscanf(m.c_str() + m.find('_'), "_%lf_%lf_%lf@%d", &beta, &A, &C, &k) != 4)
            return nullptr;
        return std::make_unique<Siri>(n, order, beta, A, C, 1 << k, m[0] == 'b');
    }
    return make_policy(m, horizon, order, seed);
}

}  // namespace bai
