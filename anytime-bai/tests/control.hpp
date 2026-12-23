#pragma once
// Random policy search: arm = random linear policy, pull = one episode with random
// physics and a random start, reward = 1 if the episode succeeds.
//   cartpole     keep the pole up for 500 steps          features: the 4 states
//   mountaincar  reach the goal within 200 steps         features: x + 0.5, v
//   acrobot      swing above the line within 500 steps   features: gym's 6 observations
// Dynamics are those of Gymnasium. Weights are standard normal, and the action is the
// sign of the linear score. Every mass, length and force is multiplied by an
// independent factor from [1/2, 3/2] in each episode.
#include "core.hpp"

#include <array>
#include <cmath>

namespace bai {

constexpr double kPi = 3.14159265358979323846;

struct Stream {
    uint64_t key, i = 0;
    double next() { return uniform(key ^ mix(++i)); }
    double range(double a, double b) { return a + (b - a) * next(); }
    double normal() {
        const double r = std::sqrt(-2 * std::log(1 - next()));
        return r * std::cos(2 * kPi * next());
    }
};

using Weights = std::array<double, 6>;

inline Weights random_policy(uint64_t key) {
    Stream s{key};
    Weights w;
    for (double& x : w) x = s.normal();
    return w;
}

inline bool cartpole(const Weights& w, Stream s) {
    const double g = 9.8, dt = 0.02, mc = s.range(.5, 1.5), mp = .1 * s.range(.5, 1.5),
                 l = .5 * s.range(.5, 1.5), push = 10 * s.range(.5, 1.5), total = mc + mp;
    double x = s.range(-.05, .05), v = s.range(-.05, .05), a = s.range(-.05, .05),
           o = s.range(-.05, .05);
    for (int t = 0; t < 500; ++t) {
        const double f = w[0] * x + w[1] * v + w[2] * a + w[3] * o > 0 ? push : -push;
        const double c = std::cos(a), n = std::sin(a), tmp = (f + mp * l * o * o * n) / total;
        const double acc = (g * n - c * tmp) / (l * (4. / 3 - mp * c * c / total));
        const double xacc = tmp - mp * l * acc * c / total;
        x += dt * v; v += dt * xacc; a += dt * o; o += dt * acc;
        if (std::abs(x) > 2.4 || std::abs(a) > 12 * 2 * kPi / 360) return false;
    }
    return true;
}

inline bool mountaincar(const Weights& w, Stream s) {
    const double force = .001 * s.range(.5, 1.5), gravity = .0025 * s.range(.5, 1.5);
    double x = s.range(-.6, -.4), v = 0;
    for (int t = 0; t < 200; ++t) {
        v += (w[0] * (x + .5) + w[1] * v > 0 ? force : -force) - std::cos(3 * x) * gravity;
        v = std::clamp(v, -.07, .07);
        x = std::clamp(x + v, -1.2, .6);
        if (x <= -1.2 && v < 0) v = 0;
        if (x >= .5) return true;
    }
    return false;
}

inline bool acrobot(const Weights& w, Stream s) {
    const double g = 9.8, m1 = s.range(.5, 1.5), m2 = s.range(.5, 1.5), l1 = s.range(.5, 1.5),
                 torque = s.range(.5, 1.5), lc1 = l1 / 2, lc2 = .5, I = 1;
    std::array<double, 4> q;
    for (double& z : q) z = s.range(-.1, .1);
    const auto slope = [&](const std::array<double, 4>& y, double u) {
        const double c2 = std::cos(y[1]), s2 = std::sin(y[1]);
        const double d1 = m1 * lc1 * lc1 + m2 * (l1 * l1 + lc2 * lc2 + 2 * l1 * lc2 * c2) + 2 * I;
        const double d2 = m2 * (lc2 * lc2 + l1 * lc2 * c2) + I;
        const double p2 = m2 * lc2 * g * std::cos(y[0] + y[1] - kPi / 2);
        const double p1 = -m2 * l1 * lc2 * y[3] * y[3] * s2 - 2 * m2 * l1 * lc2 * y[3] * y[2] * s2
            + (m1 * lc1 + m2 * l1) * g * std::cos(y[0] - kPi / 2) + p2;
        const double a2 = (u + d2 / d1 * p1 - m2 * l1 * lc2 * y[2] * y[2] * s2 - p2)
            / (m2 * lc2 * lc2 + I - d2 * d2 / d1);
        return std::array<double, 4>{y[2], y[3], -(d2 * a2 + p1) / d1, a2};
    };
    const double h = .2;
    for (int t = 0; t < 500; ++t) {
        const double score = w[0] * std::cos(q[0]) + w[1] * std::sin(q[0]) + w[2] * std::cos(q[1])
            + w[3] * std::sin(q[1]) + w[4] * q[2] + w[5] * q[3], u = score > 0 ? torque : -torque;
        const auto at = [&](const std::array<double, 4>& k, double c) {
            auto y = q;
            for (int i = 0; i < 4; ++i) y[i] += c * k[i];
            return y;
        };
        const auto k1 = slope(q, u), k2 = slope(at(k1, h / 2), u), k3 = slope(at(k2, h / 2), u),
                   k4 = slope(at(k3, h), u);
        for (int i = 0; i < 4; ++i) q[i] += h / 6 * (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i]);
        q[0] = std::remainder(q[0], 2 * kPi);
        q[1] = std::remainder(q[1], 2 * kPi);
        q[2] = std::clamp(q[2], -4 * kPi, 4 * kPi);
        q[3] = std::clamp(q[3], -9 * kPi, 9 * kPi);
        if (-std::cos(q[0]) - std::cos(q[1] + q[0]) > l1) return true;
    }
    return false;
}

inline bool episode(const std::string& task, const Weights& w, uint64_t key) {
    const Stream s{key};
    return task == "cartpole" ? cartpole(w, s) : task == "mountaincar" ? mountaincar(w, s) : acrobot(w, s);
}

}  // namespace bai
