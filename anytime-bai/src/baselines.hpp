#pragma once

#include "core.hpp"
#include <numeric>
#include <utility>

namespace bai {

class BoxThirding final : public Policy {
public:
    using Policy::Policy;

    int action() override {
        if (pending_ != none) {
            return pending_;
        }
        for (;;) {
            if (cursor_ == sweep_.size()) {
                if (in_sweep_) {
                    in_sweep_ = false;
                    if (boxes_[{0, 0}].size() < 3) {
                        destination_ = {0, 0};
                        pending_ = fresh();
                        remaining_ = 1;
                        return pending_;
                    }
                }
                sweep_.clear();
                for (auto it = boxes_.rbegin(); it != boxes_.rend(); ++it) {
                    if (it->second.size() == 3) {
                        sweep_.push_back(it->first);
                    }
                }
                cursor_ = 0;
                in_sweep_ = true;
                continue;
            }
            const auto key = sweep_[cursor_++];
            const auto [level, deferment] = key;
            auto& box = boxes_[key];
            const Key up{level + 1, 0};
            const Key shift{level, deferment + 1};
            if (box.size() != 3 || boxes_[up].size() == 3 ||
                boxes_[shift].size() == 3) {
                continue;
            }
            std::stable_sort(box.begin(), box.end(), [&](int a, int b) {
                return arms[a].score(0, 0) > arms[b].score(0, 0);
            });
            pending_ = box[0];
            boxes_[shift].push_back(box[1]);
            arms[box[2]].active = false;
            box.clear();
            destination_ = up;
            remaining_ = static_cast<int>(std::ceil(std::pow(base(), level)));
            return pending_;
        }
    }

    void observe(int id, int reward) override {
        Policy::observe(id, reward);
        if (--remaining_ == 0) {
            boxes_[destination_].push_back(id);
            pending_ = none;
        }
    }

    int native() const override {
        int top = -1;
        int winner = none;
        double value = -1;
        auto consider = [&](int level, int id) {
            const double score = arms[id].score(0, 0);
            if (level > top || (level == top &&
                (score > value || (score == value && id < winner)))) {
                top = level;
                winner = id;
                value = score;
            }
        };
        for (const auto& entry : boxes_) {
            if (entry.first.second == 0) {
                for (int id : entry.second) {
                    consider(entry.first.first, id);
                }
            }
        }
        if (pending_ != none && arms[pending_].count > 0) {
            consider(destination_.first, pending_);
        }
        return winner;
    }

private:
    using Key = std::pair<int, int>;

    static double base() {
        static const double root = [] {
            double lo = 1;
            double hi = 3;
            for (int i = 0; i < 60; ++i) {
                const double mid = (lo + hi) / 2;
                if (mid + std::pow(mid, 1.5) < 4) {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            return (lo + hi) / 2;
        }();
        return root;
    }

    std::map<Key, std::vector<int>> boxes_;
    std::vector<Key> sweep_;
    size_t cursor_ = 0;
    bool in_sweep_ = true;
    Key destination_{0, 0};
    int pending_ = none;
    int remaining_ = 0;
};

class BracketSH final : public Policy {
public:
    BracketSH(int n, const std::vector<int>& order, uint64_t seed)
        : Policy(n, order), rng_(seed) {}

    int action() override {
        const size_t b = brackets_.size();
        if (static_cast<uint64_t>(time + 1) >= b * (uint64_t{1} << b)) {
            open_bracket();
        }
        Bracket& bracket = brackets_[current_];
        return bracket.survivors[bracket.pulls % bracket.survivors.size()];
    }

    void observe(int id, int reward) override {
        Policy::observe(id, reward);
        Bracket& bracket = brackets_[current_];
        ++bracket.pulls;
        if (bracket.pulls >= stage_length(bracket)) {
            eliminate(bracket);
            bracket.pulls = 0;
            ++bracket.stage;
            if (bracket.survivors.size() == 1 || bracket.stage > bracket.stages) {
                bracket.incumbent = bracket.survivors.front();
                bracket.value = arms[bracket.incumbent].score(0, 0);
                bracket.budget *= 2;
                bracket.survivors = bracket.original;
                bracket.stage = 1;
            }
        }
        current_ = (current_ + 1) % brackets_.size();
    }

    int native() const override {
        double best_value = -1;
        int winner = arms[0].count > 0 ? 0 : seen.front();
        for (const Bracket& bracket : brackets_) {
            if (bracket.value > best_value && bracket.incumbent != none) {
                best_value = bracket.value;
                winner = bracket.incumbent;
            }
        }
        return winner;
    }

    void update_active() {
        for (int id : seen) {
            arms[id].active = false;
        }
        for (const Bracket& bracket : brackets_) {
            for (int id : bracket.survivors) {
                if (arms[id].count > 0) {
                    arms[id].active = true;
                }
            }
            if (bracket.incumbent != none) {
                arms[bracket.incumbent].active = true;
            }
        }
        arms[native()].active = true;
    }

private:
    struct Bracket {
        std::vector<int> original;
        std::vector<int> survivors;
        uint64_t budget = 0;
        uint64_t pulls = 0;
        int stage = 1;
        int stages = 1;
        int incumbent = none;
        double value = -1;
    };

    void open_bracket() {
        Bracket bracket;
        const size_t n = arms.size();
        const size_t u = std::min(n, size_t{1} << (brackets_.size() + 1));
        bracket.original.resize(u);
        if (u == n) {
            std::iota(bracket.original.begin(), bracket.original.end(), 0);
        } else {
            std::uniform_int_distribution<int> draw(0, static_cast<int>(n) - 1);
            for (int& id : bracket.original) {
                id = draw(rng_);
            }
        }
        bracket.survivors = bracket.original;
        bracket.stages = std::max(1, static_cast<int>(std::ceil(std::log2(u))));
        bracket.budget = std::max(1, static_cast<int>(std::ceil(u * std::log2(u))));
        brackets_.push_back(std::move(bracket));
    }

    static uint64_t stage_length(const Bracket& bracket) {
        const uint64_t size = bracket.survivors.size();
        return size * std::max(uint64_t{1}, bracket.budget / (size * bracket.stages));
    }

    void eliminate(Bracket& bracket) {
        if (bracket.survivors.size() <= 1) {
            return;
        }
        std::vector<double> values;
        for (int id : bracket.survivors) {
            values.push_back(arms[id].score(0, 0));
        }
        const size_t middle = values.size() / 2;
        std::nth_element(values.begin(), values.begin() + middle, values.end());
        double median = values[middle];
        if (values.size() % 2 == 0) {
            median = (median + *std::max_element(values.begin(),
                                                  values.begin() + middle)) / 2;
        }
        auto& survivors = bracket.survivors;
        survivors.erase(std::remove_if(survivors.begin(), survivors.end(),
            [&](int id) { return arms[id].score(0, 0) < median; }), survivors.end());
    }

    std::vector<Bracket> brackets_;
    size_t current_ = 0;
    std::mt19937_64 rng_;
};

// An augmented treap indexes explored arms by LCB and answers maximum-UCB
// queries on a rank prefix in expected logarithmic time.
class Prose final : public Policy {
public:
    Prose(int n, const std::vector<int>& order, Options options)
        : Policy(n, order), nodes_(n), options_(options) {}

    int action() override {
        const int t = time + 1;
        const int jmax = static_cast<int>(std::ceil(std::log2(t + 1.0)));
        if (j_ > jmax) {
            j_ = 1;
        }
        const double exponent = std::pow(static_cast<double>(j_) / jmax,
                                         std::exp(-options_.prose_gamma));
        int z = static_cast<int>(std::floor(std::pow(t, exponent)));
        if (z > size(root_) && next_ < order_.size()) {
            const int id = fresh();
            nodes_[id].priority = mix(static_cast<uint64_t>(id));
            root_ = insert(root_, id);
        }
        z = std::min(z, size(root_));
        if (static_cast<int>(limits_.size()) < j_) {
            limits_.push_back(limits_.empty() ? 0 : limits_.back());
        }
        limits_[j_ - 1] = std::max(limits_[j_ - 1], z);
        for (size_t i = j_; i < limits_.size(); ++i) {
            limits_[i] = std::max(limits_[i], limits_[i - 1]);
        }
        int selected = none;
        int previous = 0;
        for (int group = 0; group < j_; ++group) {
            const int candidate = range(root_, previous, limits_[group]);
            if (candidate != none && (selected == none ||
                nodes_[candidate].ucb > nodes_[selected].ucb)) {
                selected = candidate;
            }
            previous = limits_[group];
        }
        return selected;
    }

    void observe(int id, int reward) override {
        root_ = erase(root_, id);
        Policy::observe(id, reward);
        Node& node = nodes_[id];
        const double mean = arms[id].score(0, 0);
        const double radius = std::sqrt(options_.beta / arms[id].count);
        node.lcb = mean - radius;
        node.ucb = mean + radius;
        node.left = node.right = none;
        root_ = insert(root_, id);
        ++j_;
    }

    int native() const override {
        int id = root_;
        while (nodes_[id].left != none) {
            id = nodes_[id].left;
        }
        return id;
    }

private:
    struct Node {
        int left = none;
        int right = none;
        int size = 1;
        int best = none;
        uint64_t priority = 0;
        double lcb = -std::numeric_limits<double>::infinity();
        double ucb = std::numeric_limits<double>::infinity();
    };

    int size(int id) const { return id == none ? 0 : nodes_[id].size; }
    int best(int id) const { return id == none ? none : nodes_[id].best; }

    bool before(int a, int b) const {
        return nodes_[a].lcb > nodes_[b].lcb ||
            (nodes_[a].lcb == nodes_[b].lcb && a < b);
    }

    int better(int a, int b) const {
        if (a == none) {
            return b;
        }
        if (b == none) {
            return a;
        }
        return nodes_[a].ucb > nodes_[b].ucb ||
            (nodes_[a].ucb == nodes_[b].ucb && a < b) ? a : b;
    }

    void refresh(int id) {
        Node& node = nodes_[id];
        node.size = 1 + size(node.left) + size(node.right);
        node.best = better(id, better(best(node.left), best(node.right)));
    }

    int rotate_right(int id) {
        const int child = nodes_[id].left;
        nodes_[id].left = nodes_[child].right;
        nodes_[child].right = id;
        refresh(id);
        refresh(child);
        return child;
    }

    int rotate_left(int id) {
        const int child = nodes_[id].right;
        nodes_[id].right = nodes_[child].left;
        nodes_[child].left = id;
        refresh(id);
        refresh(child);
        return child;
    }

    int insert(int root, int id) {
        if (root == none) {
            refresh(id);
            return id;
        }
        if (before(id, root)) {
            nodes_[root].left = insert(nodes_[root].left, id);
            if (nodes_[nodes_[root].left].priority > nodes_[root].priority) {
                root = rotate_right(root);
            }
        } else {
            nodes_[root].right = insert(nodes_[root].right, id);
            if (nodes_[nodes_[root].right].priority > nodes_[root].priority) {
                root = rotate_left(root);
            }
        }
        refresh(root);
        return root;
    }

    int merge(int a, int b) {
        if (a == none || b == none) {
            return a == none ? b : a;
        }
        if (nodes_[a].priority > nodes_[b].priority) {
            nodes_[a].right = merge(nodes_[a].right, b);
            refresh(a);
            return a;
        }
        nodes_[b].left = merge(a, nodes_[b].left);
        refresh(b);
        return b;
    }

    int erase(int root, int id) {
        if (root == id) {
            return merge(nodes_[root].left, nodes_[root].right);
        }
        if (root == none) {
            throw std::logic_error("Missing PROSE arm");
        }
        if (before(id, root)) {
            nodes_[root].left = erase(nodes_[root].left, id);
        } else {
            nodes_[root].right = erase(nodes_[root].right, id);
        }
        refresh(root);
        return root;
    }

    int range(int root, int begin, int end) const {
        if (root == none || begin >= end || end <= 0 || begin >= size(root)) {
            return none;
        }
        if (begin <= 0 && end >= size(root)) {
            return best(root);
        }
        const Node& node = nodes_[root];
        const int left_size = size(node.left);
        const int left = range(node.left, begin, end);
        const int center = begin <= left_size && left_size < end ? root : none;
        const int right = range(node.right, begin - left_size - 1,
                                end - left_size - 1);
        return better(center, better(left, right));
    }

    std::vector<Node> nodes_;
    Options options_;
    std::vector<int> limits_;
    int root_ = none;
    int j_ = 1;
};

}  // namespace bai

