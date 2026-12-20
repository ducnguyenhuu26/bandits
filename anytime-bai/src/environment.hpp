#pragma once

#include "core.hpp"
#include <fstream>
#include <numeric>

namespace bai {

struct Component {
    double weight;
    double a;
    double b;
};

inline std::vector<Component> distribution(const std::string& name) {
    if (name == "uniform") {
        return {{1, 1, 1}};
    }
    if (name == "mixture") {
        return {{0.95, 1, 5}, {0.05, 5, 2}};
    }
    if (name.rfind("beta_", 0) == 0) {
        const auto separator = name.find('_', 5);
        const double a = std::stod(name.substr(5, separator - 5));
        const double b = std::stod(name.substr(separator + 1));
        if (a > 0 && b > 0) {
            return {{1, a, b}};
        }
    }
    throw std::invalid_argument("Unknown distribution: " + name);
}

inline std::vector<double> moments(const std::vector<Component>& components) {
    std::vector<double> result(29);
    int m = 1;
    for (size_t level = 0; level < result.size(); ++level, m *= 2) {
        for (const Component& c : components) {
            const double log_moment = std::lgamma(c.a + m) - std::lgamma(c.a)
                + std::lgamma(c.a + c.b) - std::lgamma(c.a + c.b + m);
            result[level] += c.weight * std::exp(log_moment);
        }
    }
    return result;
}

class Environment {
public:
    Environment(int n, uint64_t seed, const std::string& name)
        : means(n), order(n), reward_key_(mix(seed ^ 0x98be31ULL)) {
        if (name.rfind("file:", 0) == 0) {
            std::ifstream input(name.substr(5));
            for (double& mean : means) {
                if (!(input >> mean) || !std::isfinite(mean) || mean < 0 || mean > 1) {
                    throw std::runtime_error("Invalid population file");
                }
            }
            double extra;
            if (input >> extra) {
                throw std::runtime_error("Population size mismatch");
            }
        } else {
            const auto components = distribution(name);
            std::mt19937_64 rng(mix(seed ^ 0xcac374ULL));
            std::uniform_real_distribution<double> draw(0, 1);
            for (double& mean : means) {
                const Component& c = components.size() == 1 || draw(rng) < 0.95
                    ? components.front() : components.back();
                if (c.a == 1) {
                    mean = -std::expm1(std::log1p(-draw(rng)) / c.b);
                } else {
                    std::gamma_distribution<double> x(c.a, 1);
                    std::gamma_distribution<double> y(c.b, 1);
                    const double a = x(rng);
                    mean = a / (a + y(rng));
                }
            }
        }
        std::iota(order.begin(), order.end(), 0);
        std::mt19937_64 rng(mix(seed ^ 0x235f1ULL));
        std::shuffle(order.begin(), order.end(), rng);
        best = *std::max_element(means.begin(), means.end());
    }

    int reward(int id, int count) const {
        const uint64_t coordinate = (static_cast<uint64_t>(id) << 32) |
            static_cast<uint32_t>(count);
        return uniform(reward_key_ ^ coordinate) < means[id];
    }

    std::vector<double> means;
    std::vector<int> order;
    double best = 0;

private:
    uint64_t reward_key_;
};

}  // namespace bai
