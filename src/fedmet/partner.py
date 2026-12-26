"""What each institution knows and computes by itself."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np

RIDGE = 1e-4  # keeps lines without any bridge finite, but very imprecise


@dataclass
class Site:
    """One field of an institution. Everything here is private."""

    sd: float  # error standard deviation of a plot
    own_reps: int = 1  # plots for each of the institution's own lines
    bridge_plots: int = 4  # plots that are free for shared lines
    allowed: np.ndarray | None = None  # which shared lines may grow here (climate, quarantine)

    def may_grow(self, shared: int) -> np.ndarray:
        return np.ones(shared, bool) if self.allowed is None else np.asarray(self.allowed, bool)


@dataclass
class Partner:
    """An institution with its sites and its own lines, which nobody else grows."""

    name: str
    sites: Sequence[Site]
    own_lines: int
    plan: np.ndarray | None = None  # plots of each shared line at each site

    def statistics(self, sd_ge: float, plan: np.ndarray | None = None) -> np.ndarray:
        """Everything the design needs from this partner, reduced to the shared lines.

        The information matrix C of shared (s) and own (p) lines is split; the own lines are
        eliminated here. The parts S, M, k and three numbers are packed into one vector.
        """
        plan = self.plan if plan is None else plan
        return summary(
            plan,
            [x.sd for x in self.sites],
            [x.own_reps for x in self.sites],
            self.own_lines,
            sd_ge,
        )

    def coarse(self, classes: Sequence[float] = (0.7, 1.0, 1.4)) -> Partner:
        """The same partner with every error SD replaced by the nearest of a few classes."""
        near = lambda x: min(classes, key=lambda c: abs(np.log(c / x)))  # noqa: E731
        return replace(self, sites=[replace(x, sd=near(x.sd)) for x in self.sites])


def summary(plan, sds, reps, p: float, sd_ge: float) -> np.ndarray:
    """All own lines of a partner are treated alike, so eliminating them has a closed form.

    Site j gives each own line the weight w, and shared line i the weight u_i. With their sum
    W the block of the own lines is a I - b J, and each of its columns meets the shared
    lines in the same vector -c.
    """
    s = plan.shape[1]
    S, c, a, b = np.zeros((s, s)), np.zeros(s), RIDGE, 0.0
    for n, sd, r in zip(plan, sds, reps):
        u = np.where(n > 0, 1 / (sd_ge**2 + sd**2 / np.maximum(n, 1e-9)), 0.0)
        w = 1 / (sd_ge**2 + sd**2 / r) if r > 0 else 0.0
        W = u.sum() + p * w
        if W > 0:
            S += np.diag(u) - np.outer(u, u) / W
            c += u * w / W
            a += w
            b += w * w / W
    d = a - p * b
    cc = np.outer(c, c)
    return np.concatenate([(S - cc * p / d).ravel(), (cc * p / d**2).ravel(), -c * p / d,
                           [p / a * (1 + b / d), p / d, p]])  # fmt: skip


def unpack(x: np.ndarray, s: int):
    q = s * s
    return x[:q].reshape(s, s), x[q : 2 * q].reshape(s, s), x[2 * q : 2 * q + s], *x[2 * q + s :]


def average_variance(total: np.ndarray, s: int) -> float:
    """Average variance of the difference of two own lines, over all pairs in the network.

    Only sums over the partners enter. The result is the same as if one office had all data.
    Shared lines are tools: they connect the trials but are not counted themselves.
    """
    S, M, k, trace, ones, p = unpack(total, s)
    G = np.linalg.inv(S + RIDGE * np.eye(s))
    return float(2 * (p * (trace + np.sum(G * M)) - ones - k @ G @ k) / (p * (p - 1)))


def best_change(partner: Partner, total: np.ndarray, sd_ge: float) -> tuple[np.ndarray, float]:
    """The best move of one bridge plot, worked out by the partner alone.

    A plot can change its line, or move to another site of the same partner. `total` is the
    published sum over all partners. The partner replaces its own part and so knows the exact
    effect of every move without knowing the parts of the others.
    """
    s = partner.plan.shape[1]
    rest = total - partner.statistics(sd_ge)
    best, value = partner.plan, average_variance(total, s)
    grow = [np.where(site.may_grow(s))[0] for site in partner.sites]
    for j in range(len(partner.sites)):
        for out in np.where(partner.plan[j] > 0)[0]:
            for to in range(len(partner.sites)):
                for new in grow[to]:
                    if to == j and new == out:
                        continue
                    plan = partner.plan.copy()
                    plan[j, out] -= 1
                    plan[to, new] += 1
                    x = average_variance(rest + partner.statistics(sd_ge, plan), s)
                    if x < value * (1 - 1e-9):
                        best, value = plan, x
    return best, value
