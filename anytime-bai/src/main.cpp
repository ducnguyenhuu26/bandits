#include "adaptive.hpp"
#include "baselines.hpp"
#include "environment.hpp"

#include <chrono>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>

using namespace bai;

std::vector<std::string> split(const std::string& text) {
    std::istringstream input(text);
    std::vector<std::string> values;
    std::string choice;
    while (std::getline(input, choice, ',')) {
        values.push_back(choice);
    }
    return values;
}

std::unique_ptr<Policy> make_policy(const std::string& method, int n,
                                    const Environment& env, uint64_t seed,
                                    const Options& options,
                                    const std::string& population) {
    if (method == "us") {
        return std::make_unique<UniformSearch>(n, env.order);
    }
    if (method == "b3") {
        return std::make_unique<BoxThirding>(n, env.order);
    }
    if (method == "bsh") {
        return std::make_unique<BracketSH>(n, env.order, mix(seed ^ 0x84373ULL));
    }
    if (method == "prose") {
        return std::make_unique<Prose>(n, env.order, options);
    }
    const std::vector<std::string> adaptive_methods{
        "ours", "no_reserve", "fixed_beta13", "known_moments",
        "local_winner", "local_loser", "local_both",
        "fixed_beta12", "fixed_beta15", "fixed_cap", "fixed_triple",
        "local_triple", "naive_survival", "empirical_readout",
        "known_beta13", "no_reserve_known_beta13",
    };
    if (std::find(adaptive_methods.begin(), adaptive_methods.end(), method)
        == adaptive_methods.end()) {
        throw std::invalid_argument("Unknown method: " + method);
    }
    std::vector<double> known;
    if (method == "known_moments") {
        known = moments(distribution(population));
    }
    return std::make_unique<Adaptive>(n, env.order, options, method, known);
}

void evaluate(Policy& policy, const Environment& env, uint64_t seed,
              const std::string& population, const std::string& method,
              const std::vector<std::string>& readouts,
              const std::vector<double>& epsilon, double elapsed,
              const PairPrior& prior) {
    if (auto* bsh = dynamic_cast<BracketSH*>(&policy)) {
        bsh->update_active();
    }
    double best_seen = 0;
    double best_active = 0;
    int active = 0;
    int max_pulls = 0;
    int counted = 0;
    for (int id : policy.seen) {
        const Arm& arm = policy.arms[id];
        best_seen = std::max(best_seen, env.means[id]);
        max_pulls = std::max(max_pulls, arm.count);
        counted += arm.count;
        if (arm.active) {
            best_active = std::max(best_active, env.means[id]);
            ++active;
        }
    }
    if (counted != policy.time) {
        throw std::logic_error("Evaluator budget conservation failed");
    }
    auto* adaptive = dynamic_cast<Adaptive*>(&policy);
    const std::string level_metrics = policy.levels();
    for (const std::string& readout : readouts) {
        int id;
        if (readout == "native") {
            id = policy.native();
        } else if (readout == "controlled") {
            id = policy.best(1, 1);
        } else if (readout == "shared_eb") {
            id = policy.best(prior.a, prior.b);
        } else if (readout == "all_observed") {
            id = policy.best(1, 1, true);
        } else {
            throw std::invalid_argument("Unknown readout");
        }
        if (id < 0 || policy.arms[id].count == 0 ||
            (readout != "all_observed" && !policy.arms[id].active)) {
            throw std::logic_error("Invalid recommended arm");
        }
        const double quality = env.means[id];
        const double regret = env.best - quality;
        const double estimation = (readout == "all_observed" ? best_seen : best_active)
            - quality;
        std::cout << seed << ',' << population << ',' << method << ','
                  << env.means.size() << ',' << policy.time << ',' << readout
                  << ',' << id << ',' << quality << ',' << env.best << ',' << regret
                  << ',' << env.best - best_seen << ','
                  << (readout == "all_observed" ? 0 : best_seen - best_active)
                  << ',' << estimation << ',' << policy.seen.size() << ','
                  << max_pulls << ',' << active << ',' << elapsed << ','
                  << (adaptive && adaptive->fallback) << ','
                  << (adaptive && adaptive->clipped);
        for (double threshold : epsilon) {
            std::cout << ',' << (regret > threshold);
        }
        std::cout << ',' << level_metrics << '\n';
    }
}

int main(int argc, char** argv) {
    try {
        if (argc != 15) {
            throw std::invalid_argument(
                "Usage: bai N seed_start count population methods checkpoints "
                "readouts epsilon reserve gamma eta cap smoothing beta:prose_gamma");
        }
        const int n = std::stoi(argv[1]);
        const uint64_t first_seed = std::stoull(argv[2]);
        const int count = std::stoi(argv[3]);
        const std::string population = argv[4];
        const auto methods = split(argv[5]);
        const auto checkpoint_strings = split(argv[6]);
        const auto readouts = split(argv[7]);
        std::vector<double> epsilon;
        for (const auto& value : split(argv[8])) {
            epsilon.push_back(std::stod(value));
        }
        Options options;
        options.reserve = std::stod(argv[9]);
        options.gamma = std::stod(argv[10]);
        options.eta = std::stod(argv[11]);
        options.cap = std::stoi(argv[12]);
        options.smoothing = std::stod(argv[13]);
        const std::string prose = argv[14];
        options.beta = std::stod(prose.substr(0, prose.find(':')));
        options.prose_gamma = std::stod(prose.substr(prose.find(':') + 1));
        std::vector<int> checkpoints;
        for (const auto& value : checkpoint_strings) {
            checkpoints.push_back(std::stoi(value));
        }
        if (n <= 0 || count <= 0 || checkpoints.empty() ||
            checkpoints.front() < 1 || checkpoints.back() > n ||
            !std::is_sorted(checkpoints.begin(), checkpoints.end()) ||
            std::adjacent_find(checkpoints.begin(), checkpoints.end()) != checkpoints.end() ||
            options.cap < 3 || options.smoothing <= 0 || options.reserve < 0) {
            throw std::invalid_argument("Invalid experiment parameters");
        }
        std::cout << std::setprecision(17);
        for (int i = 0; i < count; ++i) {
            const uint64_t seed = first_seed + i;
            Environment env(n, seed, population);
            for (const auto& method : methods) {
                auto policy = make_policy(method, n, env, seed, options, population);
                PairPrior prior;
                auto start = std::chrono::steady_clock::now();
                double elapsed = 0;
                for (int checkpoint : checkpoints) {
                    for (int t = policy->time; t < checkpoint; ++t) {
                        const int id = policy->action();
                        const int reward = env.reward(id, policy->arms.at(id).count);
                        const Arm& before = policy->arms[id];
                        const int discoveries = static_cast<int>(policy->seen.size())
                            + (before.count == 0);
                        prior.update(before, reward, discoveries);
                        policy->observe(id, reward);
                    }
                    elapsed += std::chrono::duration<double>(
                        std::chrono::steady_clock::now() - start).count();
                    evaluate(*policy, env, seed, population, method,
                             readouts, epsilon, elapsed, prior);
                    start = std::chrono::steady_clock::now();
                }
            }
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}

