// Checks the pathwise lemmas behind the upper bound (appendix "Analysis of the
// Anytime Rule") on the real UnitStep class, for random and adversarial rewards.
// After every completed sweep n and for every row k with i rows before it:
//   (a) -i/2 <= G_k <= 3i/2,  G_k = (n+1) shat_k - A_k - 1/2
//   (b) perfect arms waiting in row k: Q_k <= 2i + 1
//   (c) promotions P_k <= A_k + 1/2 + 3i/2 + lambda n^gamma r_k
//   (d) a perfect arm present since sweep v: lambda (n^g - v^g) r_k < 2i + 1
//   (e) an arm with f failures present since v:
//       lambda (n^g - v^g) r_k <= #{arms ever seen in row k with <= f failures} + 2i + 2
// Usage: backlog_check <sweeps> <seeds>
#include <sstream>
#include <iostream>
#include <set>
#define private public
#define protected public
#include "unitstep.hpp"
#undef private
#undef protected
#include <numeric>
using namespace bai;

int main(int argc, char** argv) {
    const int sweeps = std::stoi(argv[1]), seeds = std::stoi(argv[2]);
    double worst[5] = {0, 0, 0, 0, 0};  // max of lhs / rhs
    long long checks = 0, bad = 0;
    std::vector<int> order(sweeps + 2);
    std::iota(order.begin(), order.end(), 0);
    for (int mode = 0; mode < 8; ++mode)
    for (int L0 : {1, 2, 8, 32})
    for (double lambda : {0.0, 0.1, 1.0})
    for (int seed = 0; seed < seeds; ++seed) {
        Options o; o.reserve = lambda;
        if (mode == 1) { o.gamma = 0.9; o.eta = 1.02; }
        UnitStep p(sweeps + 2, order, o, true, {}, L0, -1);
        std::mt19937_64 rng(seed * 1000 + mode * 10 + L0);
        std::uniform_real_distribution<double> U(0, 1);
        std::vector<double> mu(sweeps + 2);
        for (double& m : mu) m = 1 - std::pow(U(rng), 1.0 / (mode == 2 ? 1.2 : mode == 3 ? 5 : 3));
        std::vector<int> since(sweeps + 2, 0), at(sweeps + 2, 0);
        std::map<int, std::vector<int>> entered;  // row -> failures of all arrivals
        int n = 0; long long t = 0; const long long cap = 60LL * sweeps + 20000;
        while (t < cap) {
            const int id = p.action();
            if (p.arms[id].count == 0) {  // sweep n complete
                double x = p.first_successes_ + .5; int i = 0;
                for (int k = 1; n > 0 && k < (int)p.rows_.size(); k = p.next(k), ++i) {
                    auto& row = p.rows_[k];
                    const long long A = k == 1 ? p.first_successes_ : p.rows_[p.prev(k)].finishes_perfect;
                    const long long incoming = k == 1 ? n : p.rows_[p.prev(k)].promotions;
                    if (incoming == 0) break;
                    const double G = x - A - .5, r = lambda * p.shape(k, 0);
                    const double Q = A - row.starts_perfect, ng = std::pow(n, o.gamma);
                    auto chk = [&](int c, double l, double u) {
                        ++checks; if (l > u + 1e-7 * (1 + std::fabs(u))) { ++bad;
                            if (bad < 10) std::cout << "FAIL " << char('a' + c) << " mode " << mode << " L0 " << L0
                                << " n " << n << " k " << k << ' ' << l << " > " << u << '\n'; }
                        if (u > 0) worst[c] = std::max(worst[c], l / u); };
                    chk(0, G, 1.5 * i); chk(0, -G, .5 * i); chk(1, Q, 2 * i + 1);
                    chk(2, row.promotions, A + .5 + 1.5 * i + r * ng);
                    auto& e = entered[k]; std::vector<int> cum;
                    for (auto& bin : row.bins) for (int a : bin.second) {
                        if (at[a] != k) { at[a] = k; since[a] = n; }
                    }
                    if (n % 64 == 0 && lambda > 0) {
                        std::vector<int> s = e; std::sort(s.begin(), s.end());
                        for (auto& bin : row.bins) { const int f = k - bin.first;
                            int v = n; for (int a : bin.second) v = std::min(v, since[a]);
                            const double wait = r * (ng - std::pow(v, o.gamma));
                            if (f == 0) chk(3, wait, 2 * i + 1);
                            chk(4, wait, (std::upper_bound(s.begin(), s.end(), f) - s.begin()) + 2 * i + 2); }
                    }
                    const long long An = row.finishes_perfect;
                    x *= (An + .5) / (row.starts_perfect + 1.0);
                }
                if (n >= sweeps) break;
                ++n;
            }
            const int c = p.arms[id].count; int y;
            switch (mode) {
                case 4: y = 1; break;                                   // never fails
                case 5: y = (n / 97) % 2 ? 1 : U(rng) < .3; break;      // bursts of perfect arms
                case 6: y = c < 8 || (n / 50) % 3 == 0; break;          // synchronized failures
                case 7: y = (n * n / 400) % 2 ? c < 40 : c < 2; break;  // depth-dependent bursts
                default: y = U(rng) < mu[id];
            }
            const int before = p.pending_, rem = p.remaining_;
            p.observe(id, y); ++t;
            const int cc = p.arms[id].count;
            if (c == 0 || (before != none && rem == 1)) entered[cc].push_back(cc - p.arms[id].wins);
        }
    }
    std::cout << "checks " << checks << " violations " << bad << "\nlargest ratio to the bound: ";
    for (double w : worst) std::cout << w << ' ';
    std::cout << '\n';
}
