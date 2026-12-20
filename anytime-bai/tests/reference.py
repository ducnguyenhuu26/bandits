"""Independent list-based reference for small adaptive-policy fixtures."""

from collections import defaultdict
from math import floor


class Reference:
    def __init__(self, n, reserve=1.0):
        self.n = n
        self.reserve = reserve
        self.rows = defaultdict(list)
        self.counts = {}
        self.wins = {}
        self.p = defaultdict(int)
        self.B = defaultdict(int)
        self.A = defaultdict(int)
        self.snapshot = {}
        self.discoveries = 0
        self.successes = 0
        self.pending = None
        self.remaining = 0
        self.m = 1
        self.target = None
        self.a = self.b = 1.0

    def action(self):
        if self.pending is not None:
            return self.pending
        while 3 * self.m <= self.discoveries:
            m = self.m
            if self.target is None:
                raw = floor(min(
                    self.discoveries / (3 * m),
                    self.discoveries * self.snapshot[m]
                    + self.reserve * self.discoveries ** (2 / 3) / m ** (9 / 8),
                ))
                incoming = self.discoveries if m == 1 else self.p[m // 2]
                self.target = max(self.p[m], min(raw, incoming // 2))
            if self.p[m] < self.target:
                row = self.rows[m]
                winner = max(row, key=self.wins.__getitem__)
                row.remove(winner)
                loser = min(row, key=self.wins.__getitem__)
                row.remove(loser)
                self.pending = winner
                self.remaining = m
                self.perfect = self.wins[winner] == m
                return winner
            self.m *= 2
            self.target = None
        return self.discoveries

    def observe(self, arm, reward):
        self.counts[arm] = self.counts.get(arm, 0) + 1
        self.wins[arm] = self.wins.get(arm, 0) + reward
        if self.pending is None:
            self.discoveries += 1
            self.successes += reward
            self.rows[1].append(arm)
            self.snapshot = {1: (self.successes + 0.5) / (self.discoveries + 1)}
            m = 1
            while m <= self.discoveries:
                self.snapshot[2 * m] = self.snapshot[m] * (
                    (self.A[2 * m] + 0.5) / (self.B[m] + 1)
                )
                m *= 2
            u = self.snapshot[1]
            v = self.snapshot[2] - u * u
            self.a = self.b = 1.0
            if self.B[1] > 0 and v > 0:
                kappa = min(10000, max(0.001, u * (1 - u) / v - 1))
                self.a = u * kappa
                self.b = (1 - u) * kappa
            self.m = 1
            self.target = None
        else:
            self.remaining -= 1
            if self.remaining == 0:
                m = self.m
                self.p[m] += 1
                if self.perfect:
                    self.B[m] += 1
                    self.A[2 * m] += self.wins[arm] == 2 * m
                self.rows[2 * m].append(arm)
                self.pending = None

    def recommend(self):
        candidates = [
            max(row, key=self.wins.__getitem__)
            for row in self.rows.values() if row
        ]
        if self.pending is not None:
            candidates.append(self.pending)
        return max(candidates, key=lambda arm: (
            (self.wins[arm] + self.a) / (self.counts[arm] + self.a + self.b),
            -arm,
        ))
