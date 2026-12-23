"""Replay the episodes of control_check.cpp in Gymnasium's own environments.

python tests/check_control.py <outcomes file>
"""
import math
import sys

import gymnasium as gym
import numpy as np

M = 2**64 - 1


def mix(x):
    x = (x + 0x9E3779B97F4A7C15) & M
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & M
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & M
    return x ^ (x >> 31)


class Stream:
    def __init__(self, key):
        self.key, self.i = key, 0

    def next(self):
        self.i += 1
        return (mix(self.key ^ mix(self.i)) >> 11) * 2.0**-53

    def range(self, a, b):
        return a + (b - a) * self.next()

    def normal(self):
        r = math.sqrt(-2 * math.log(1 - self.next()))
        return r * math.cos(2 * math.pi * self.next())


def weights(i):
    s = Stream(mix(i))
    return [s.normal() for _ in range(6)]


def cartpole(w, s):
    e = gym.make("CartPole-v1").unwrapped
    e.reset(seed=0)
    e.masscart, e.masspole = s.range(.5, 1.5), .1 * s.range(.5, 1.5)
    e.length, e.force_mag = .5 * s.range(.5, 1.5), 10 * s.range(.5, 1.5)
    e.total_mass, e.polemass_length = e.masscart + e.masspole, e.masspole * e.length
    e.state = np.array([s.range(-.05, .05) for _ in range(4)])
    for _ in range(500):
        if e.step(int(np.dot(w[:4], e.state) > 0))[2]:
            return 0
    return 1


def mountaincar(w, s):
    e = gym.make("MountainCar-v0").unwrapped
    e.reset(seed=0)
    e.force, e.gravity = .001 * s.range(.5, 1.5), .0025 * s.range(.5, 1.5)
    e.state = (s.range(-.6, -.4), 0.0)
    for _ in range(200):
        x, v = e.state
        if e.step(2 if w[0] * (x + .5) + w[1] * v > 0 else 0)[2]:
            return 1
    return 0


def acrobot(w, s):
    e = gym.make("Acrobot-v1").unwrapped
    e.reset(seed=0)
    e.LINK_MASS_1, e.LINK_MASS_2, e.LINK_LENGTH_1 = (s.range(.5, 1.5) for _ in range(3))
    e.LINK_COM_POS_1 = e.LINK_LENGTH_1 / 2
    torque = s.range(.5, 1.5)
    e.AVAIL_TORQUE = [-torque, 0, torque]
    e.state = np.array([s.range(-.1, .1) for _ in range(4)])
    for _ in range(500):
        a, b, c, d = e.state
        f = (math.cos(a), math.sin(a), math.cos(b), math.sin(b), c, d)
        e.step(2 if np.dot(w, f) > 0 else 0)
        a, b = e.state[:2]
        if -math.cos(a) - math.cos(b + a) > e.LINK_LENGTH_1:  # line scaled with the link
            return 1
    return 0


count, bad = {}, {}
for line in open(sys.argv[1]):
    task, i, j, r = line.split()
    r2 = globals()[task](weights(int(i)), Stream(mix(1000 * int(i) + int(j))))
    n = count.setdefault(task, [0, 0])
    n[0] += 1
    n[1] += int(r)
    bad[task] = bad.get(task, 0) + (int(r) != r2)
for task in count:
    print(f"{task}: {count[task][0]} episodes, {count[task][1]} successes, {bad[task]} mismatches")
