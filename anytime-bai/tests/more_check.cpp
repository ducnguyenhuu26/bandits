// ASHA against a direct transcription of get_job (Li et al. 2020, Alg. 2).
#include "more_methods.hpp"
#include <iostream>
using namespace bai;
int main() {
    long long steps = 0;
    for (int eta = 2; eta <= 4; ++eta) for (uint64_t s = 0; s < 40; ++s) {
        std::vector<int> order(5000);
        std::iota(order.begin(), order.end(), 0);
        Asha a(5000, order, eta);
        std::vector<std::vector<std::pair<double, int>>> rung(1);
        std::vector<std::set<int>> gone(1);
        std::vector<int> n(5000), w(5000);
        int fresh = 0;
        for (int t = 0; t < 3000;) {
            int id = -1, level = 0;
            for (int k = int(rung.size()) - 1; k >= 0 && id < 0; --k) {
                auto r = rung[k];
                std::sort(r.begin(), r.end());
                for (size_t i = 0; i < r.size() / eta && id < 0; ++i)
                    if (!gone[k].count(r[i].second)) { id = r[i].second; level = k + 1; gone[k].insert(id); }
            }
            if (id < 0) id = fresh++;
            int target = 1;
            for (int i = 0; i < level; ++i) target *= eta;
            while (n[id] < target) {
                const int x = a.action();
                if (x != id) { std::cout << "mismatch eta " << eta << " seed " << s << " t " << t << "\n"; return 1; }
                const int y = uniform(mix(s) ^ (uint64_t(id) << 32 | n[id])) < uniform(mix(s + 999) ^ id);
                a.observe(x, y); ++n[id]; w[id] += y; ++t; ++steps;
            }
            if (level == int(rung.size())) { rung.emplace_back(); gone.emplace_back(); }
            rung[level].push_back({-double(w[id]) / n[id], id});
        }
    }
    std::cout << "ASHA agrees on " << steps << " pulls\n";
}
