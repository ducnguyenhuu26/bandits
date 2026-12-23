// Prints episode outcomes for tests/check_control.py: task policy episode success.
#include "control.hpp"
#include <iostream>
int main() {
    for (const std::string task : {"cartpole", "mountaincar", "acrobot"})
        for (int i = 0, kept = 0; kept < 60; ++i) {
            const auto w = bai::random_policy(bai::mix(i));
            int wins = 0;
            for (int j = 0; j < 8; ++j) wins += bai::episode(task, w, bai::mix(1000 * i + j));
            if (wins == 0 && i % 40) continue;  // keep mostly policies that sometimes succeed
            ++kept;
            for (int j = 0; j < 8; ++j)
                std::cout << task << ' ' << i << ' ' << j << ' '
                          << bai::episode(task, w, bai::mix(1000 * i + j)) << '\n';
        }
}
