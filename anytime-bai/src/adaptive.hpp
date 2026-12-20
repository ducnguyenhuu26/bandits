#pragma once

#include "core.hpp"
#include <array>
#include <sstream>

namespace bai {

struct Row {
    std::map<int, std::deque<int>> bins;
    std::deque<int> arrival;
    int size = 0;
    int perfect = 0;
    int promotions = 0;
    int starts_perfect = 0;
    int finishes_perfect = 0;
    double survival = 0;
    int raw = 0;
    int target = 0;

    void insert(int id, int wins, int m, bool triple) {
        bins[wins].push_back(id);
        if (triple) {
            arrival.push_back(id);
        }
        ++size;
        perfect += wins == m;
    }

    int pop(bool highest, int m) {
        auto it = highest ? std::prev(bins.end()) : bins.begin();
        const int id = it->second.front();
        it->second.pop_front();
        --size;
        perfect -= it->first == m;
        if (it->second.empty()) {
            bins.erase(it);
        }
        return id;
    }

    void remove(int id, int wins, int m) {
        auto it = bins.find(wins);
        auto pos = std::find(it->second.begin(), it->second.end(), id);
        if (pos == it->second.end()) {
            throw std::logic_error("Missing row member");
        }
        it->second.erase(pos);
        if (it->second.empty()) {
            bins.erase(it);
        }
        --size;
        perfect -= wins == m;
    }
};

class Adaptive final : public Policy {
public:
    Adaptive(int n, const std::vector<int>& order, Options options,
             std::string mode = "ours", std::vector<double> moments = {})
        : Policy(n, order), options_(options), mode_(std::move(mode)),
          moments_(std::move(moments)) {
        if (mode_ == "no_reserve" || mode_ == "no_reserve_known_beta13") {
            options_.reserve = 0;
        }
        local_winner_ = mode_ == "local_winner" || mode_ == "local_both";
        local_loser_ = mode_ == "local_loser" || mode_ == "local_both";
        track_order_ = local_winner_ || local_loser_;
        triple_ = mode_ == "local_triple" || mode_ == "fixed_triple";
        naive_mode_ = mode_ == "naive_survival";
        fixed_schedule_ = track_order_ || mode_ == "fixed_triple" ||
            mode_.rfind("fixed_", 0) == 0 || mode_ == "known_moments" ||
            mode_ == "known_beta13" || mode_ == "no_reserve_known_beta13";

        // Cache level constants without changing floating-point operation order.
        for (size_t level = 0; level < rows.size(); ++level) {
            reserve_divisor_[level] = std::pow(depth(level), options_.eta);
            if (fixed_schedule_) {
                fixed_moments_[level] = fixed_moment(level);
            }
        }
    }

    int action() override {
        if (pending != none) {
            return pending;
        }

        while (sweeping_ && options_.cap * depth(level_) <= discoveries) {
            Row& row = rows[level_];
            const int m = depth(level_);
            if (!target_ready_) {
                const int incoming = level_ == 0
                    ? discoveries : rows[level_ - 1].promotions;
                const double moment = allocation_moment(level_);
                const double reserve = reserve_mass_ / reserve_divisor_[level_];
                row.raw = static_cast<int>(std::min(
                    static_cast<double>(discoveries / (options_.cap * m)),
                    discoveries * moment + reserve));
                row.target = std::max(row.promotions,
                                      std::min(row.raw, incoming / 2));
                target_ready_ = true;
            }
            if (row.promotions < row.target) {
                start_promotion(row, m);
                return pending;
            }
            ++level_;
            target_ready_ = false;
        }

        sweeping_ = false;
        return fresh();
    }

    void observe(int id, int reward) override {
        Policy::observe(id, reward);
        if (pending == none) {
            ++discoveries;
            first_successes += reward;
            rows[0].insert(id, reward, 1, triple_ || track_order_);
            snapshot();
            level_ = 0;
            target_ready_ = false;
            sweeping_ = true;
            return;
        }

        if (id != pending) {
            throw std::logic_error("Interrupted commitment");
        }
        --remaining;
        if (remaining == 0) {
            Row& row = rows[level_];
            const int m = depth(level_);
            ++row.promotions;
            if (started_perfect_) {
                ++row.starts_perfect;
                row.finishes_perfect += arms[id].wins == 2 * m;
            }
            rows[level_ + 1].insert(id, arms[id].wins, 2 * m, triple_ || track_order_);
            pending = none;
        }
    }

    int native() const override {
        if (mode_ == "empirical_readout") {
            return row_best(0, 0);
        }
        if (mode_ == "known_beta13" || mode_ == "no_reserve_known_beta13") {
            return row_best(1, 3);
        }
        return row_best(a_, b_);
    }

    int row_best(double a, double b) const {
        int winner = none;
        double value = -1.0;
        auto consider = [&](int id) {
            const double score = arms[id].score(a, b);
            if (score > value || (score == value && id < winner)) {
                winner = id;
                value = score;
            }
        };
        for (const Row& row : rows) {
            if (!row.bins.empty()) {
                // FIFO tie rule within the highest success bin.
                consider(row.bins.rbegin()->second.front());
            }
        }
        if (pending != none) {
            consider(pending);
        }
        return winner;
    }

    std::string levels() const override {
        std::ostringstream out;
        for (size_t i = 0; i < rows.size(); ++i) {
            const Row& row = rows[i];
            if (row.size == 0 && row.promotions == 0 &&
                (pending == none || static_cast<int>(i) != level_)) {
                continue;
            }
            if (out.tellp() > 0) {
                out << ';';
            }
            out << depth(i) << ':' << row.size << ':' << row.promotions
                << ':' << row.starts_perfect << ':' << row.finishes_perfect
                << ':' << row.survival << ':' << row.raw << ':' << row.target
                << ':' << (pending != none && static_cast<int>(i) == level_)
                << ':' << row.perfect;
        }
        return out.str();
    }

    void validate() const {
        int accounted = discoveries;
        int active = 0;
        std::vector<bool> visited(arms.size());
        for (size_t i = 0; i < rows.size(); ++i) {
            const Row& row = rows[i];
            const int m = depth(i);
            const int incoming = i == 0 ? discoveries : rows[i - 1].promotions;
            const int partial = pending != none && static_cast<int>(i) == level_;
            if (row.size != incoming - 2 * row.promotions - 2 * partial ||
                row.finishes_perfect > row.starts_perfect ||
                row.starts_perfect > row.promotions) {
                throw std::logic_error("Row conservation failed");
            }
            accounted += m * row.promotions;
            int occupancy = 0;
            for (const auto& entry : row.bins) {
                for (int id : entry.second) {
                    if (visited[id] || !arms[id].active ||
                        arms[id].count != m || arms[id].wins != entry.first) {
                        throw std::logic_error("Invalid row member");
                    }
                    visited[id] = true;
                    ++occupancy;
                }
            }
            if (occupancy != row.size) {
                throw std::logic_error("Bin occupancy mismatch");
            }
            active += occupancy;
        }
        if (pending != none) {
            accounted += depth(level_) - remaining;
            if (visited[pending] || !arms[pending].active) {
                throw std::logic_error("Invalid pending winner");
            }
            visited[pending] = true;
            ++active;
        }
        int observed = 0;
        int actual_active = 0;
        for (int id : seen) {
            observed += arms[id].count;
            actual_active += arms[id].active;
            if (arms[id].active != visited[id]) {
                throw std::logic_error("Active set mismatch");
            }
        }
        if (accounted != time || observed != time || active != actual_active) {
            throw std::logic_error("Pull conservation failed");
        }
    }

    static int depth(size_t i) { return 1 << i; }

    std::array<Row, 29> rows;
    int discoveries = 0;
    int first_successes = 0;
    int pending = none;
    int remaining = 0;
    bool fallback = true;
    bool clipped = false;

private:
    void snapshot() {
        const double s = options_.smoothing;
        const double u = (first_successes + s) / (discoveries + 2 * s);
        rows[0].survival = u;
        for (size_t i = 1; i < rows.size() && depth(i - 1) <= discoveries; ++i) {
            const Row& previous = rows[i - 1];
            const double rho = (previous.finishes_perfect + s) /
                (previous.starts_perfect + 2 * s);
            rows[i].survival = previous.survival * rho;
        }
        const double v = rows[1].survival - u * u;
        fallback = rows[0].starts_perfect == 0 || v <= 0 || u <= 0 || u >= 1;
        clipped = false;
        a_ = b_ = 1;
        if (!fallback) {
            const double raw = u * (1 - u) / v - 1;
            const double kappa = std::clamp(raw, 0.001, 10000.0);
            clipped = raw != kappa;
            a_ = u * kappa;
            b_ = (1 - u) * kappa;
        }

        if (naive_mode_) {
            for (size_t i = 0; i < rows.size() && depth(i) <= discoveries; ++i) {
                naive_[i] = (rows[i].perfect + s) / (rows[i].size + 2 * s);
            }
        }
        reserve_mass_ = options_.reserve * std::pow(discoveries, options_.gamma);
    }

    double allocation_moment(int level) const {
        if (fixed_schedule_) {
            return fixed_moments_[level];
        }
        return naive_mode_ ? naive_[level] : rows[level].survival;
    }

    double fixed_moment(int level) const {
        const double m = depth(level);
        if (mode_ == "fixed_cap") {
            return 1.0;
        }
        if (mode_ == "fixed_beta12") {
            return 2 / ((m + 1) * (m + 2));
        }
        if (mode_ == "fixed_beta15") {
            return 120 / ((m + 1) * (m + 2) * (m + 3) * (m + 4) * (m + 5));
        }
        if (track_order_ || mode_ == "fixed_beta13" || mode_ == "fixed_triple" ||
            mode_ == "known_beta13" ||
            mode_ == "no_reserve_known_beta13") {
            return 6 / ((m + 1) * (m + 2) * (m + 3));
        }
        if (mode_ == "known_moments") {
            return moments_.at(level);
        }
        throw std::logic_error("Unsupported fixed schedule");
    }

    // Keep FIFO order for all survivors. Lazy deletion skips entries already
    // retired or promoted globally, including those no longer at this depth.
    int pop_local(Row& row, int m, bool highest) {
        std::array<int, 3> pool{};
        int size = 0;
        while (!row.arrival.empty() && size < 3) {
            const int id = row.arrival.front();
            row.arrival.pop_front();
            if (arms[id].active && arms[id].count == m && id != pending) {
                pool[size++] = id;
            }
        }
        if (size == 0) {
            throw std::logic_error("Empty screening pool");
        }
        int chosen = pool[0];
        for (int i = 1; i < size; ++i) {
            const int diff = arms[pool[i]].wins - arms[chosen].wins;
            if (highest ? diff > 0 : diff < 0) {
                chosen = pool[i];
            }
        }
        for (int i = size - 1; i >= 0; --i) {
            if (pool[i] != chosen) {
                row.arrival.push_front(pool[i]);
            }
        }
        row.remove(chosen, arms[chosen].wins, m);
        return chosen;
    }

    void start_promotion(Row& row, int m) {
        int loser;
        if (triple_) {
            std::vector<int> candidates;
            const int count = std::min(3, row.size);
            for (int i = 0; i < count; ++i) {
                const int id = row.arrival.front();
                row.arrival.pop_front();
                row.remove(id, arms[id].wins, m);
                candidates.push_back(id);
            }
            std::stable_sort(candidates.begin(), candidates.end(),
                [&](int a, int b) { return arms[a].wins > arms[b].wins; });
            pending = candidates.front();
            loser = candidates.back();
            if (count == 3) {
                const int median = candidates[1];
                row.insert(median, arms[median].wins, m, true);
            }
        } else {
            pending = local_winner_ ? pop_local(row, m, true) : row.pop(true, m);
            loser = local_loser_ ? pop_local(row, m, false) : row.pop(false, m);
        }
        arms[loser].active = false;
        started_perfect_ = arms[pending].wins == m;
        remaining = m;
    }

    Options options_;
    std::string mode_;
    std::vector<double> moments_;
    std::array<double, 29> naive_{};
    std::array<double, 29> reserve_divisor_{};
    std::array<double, 29> fixed_moments_{};
    bool fixed_schedule_ = false;
    bool naive_mode_ = false;
    int level_ = 0;
    bool sweeping_ = false;
    bool target_ready_ = false;
    bool started_perfect_ = false;
    bool triple_ = false;
    bool track_order_ = false;
    bool local_winner_ = false;
    bool local_loser_ = false;
    double a_ = 1;
    double b_ = 1;
    double reserve_mass_ = 0;
};

}  // namespace bai

