"""The rounds between the partners and the server."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from .partner import Partner, average_variance, best_change
from .reference import common_checks
from .secure import mask, pairwise_keys, unmask_sum


@dataclass
class Result:
    plans: dict[str, np.ndarray]
    history: list[float]  # average variance after each round
    messages: int
    seen: list[np.ndarray] = field(repr=False, default_factory=list)  # all the server learned


class Network:
    """Connects the partners. `log` keeps every sum that the server sees."""

    def __init__(self, partners: Sequence[Partner], sd_ge: float):
        if len({p.name for p in partners}) != len(partners):
            raise ValueError("partners need different names")
        self.partners, self.sd_ge = list(partners), sd_ge
        self.keys = pairwise_keys([p.name for p in partners])
        self.round, self.log, self.messages = 0, [], 0

    def total(self) -> np.ndarray:
        """One secure sum over all partners."""
        self.round += 1
        out = [
            mask(p.name, p.statistics(self.sd_ge), self.keys[p.name], f"sum-{self.round}")
            for p in self.partners
        ]
        self.messages += len(out)
        self.log.append(unmask_sum(out))
        return self.log[-1]

    def start(self, shared: int) -> None:
        """A public starting plan: every site takes the most widely adapted lines it may grow."""
        sites = [site.may_grow(shared) for p in self.partners for site in p.sites]
        breadth = np.sum(sites, 0)
        for p in self.partners:
            p.plan = np.array([common_checks(site, shared, breadth) for site in p.sites])

    def design(self, shared: int, rounds: int = 60, together: int = 3, seed: int = 0) -> Result:
        """Improve the bridges until no partner finds a better exchange.

        together: how many partners change their plan in the same round. With 1 the search is
        a little better, but the change of the sum then belongs to one known partner.
        """
        rng = np.random.default_rng(seed)
        self.start(shared)
        total = self.total()
        history, quiet = [average_variance(total, shared)], 0
        together = min(together, len(self.partners))
        while len(history) <= rounds and quiet < 2 * len(self.partners):
            team = rng.choice(len(self.partners), together, replace=False)
            old = {i: self.partners[i].plan for i in team}
            for i in team:
                p = self.partners[i]
                p.plan, _ = best_change(p, total, self.sd_ge)
            new = self.total()
            value = average_variance(new, shared)
            if value < history[-1] * (1 - 1e-7):
                total, quiet = new, 0
                history.append(value)
            else:  # the changes disturbed each other: take them back
                for i in team:
                    self.partners[i].plan = old[i]
                quiet += 1
        return Result({p.name: p.plan for p in self.partners}, history, self.messages, self.log)


def pooled_variances(
    histories: Sequence[tuple[np.ndarray, np.ndarray]], keys=None
) -> dict[str, float]:
    """Error and interaction variance from past trials, using sums of squares only.

    histories: for each partner arrays (yields: lines x sites x plots). Each partner computes
    its mean squares; only sums over all partners are revealed.

    Missing plots (NaN) are allowed. With n plots in a cell, the expected sum of squares for
    interaction of the cell means is (l-1)(e-1) (ge + error * mean of 1/n), so the harmonic mean
    of n takes the place of the number of plots. Lines without any yield at some site count for
    the error only.
    """
    names = [f"partner {i}" for i in range(len(histories))]
    keys = keys or pairwise_keys(names)
    parts = []
    for y in histories:
        y = np.asarray(y, float)
        n = np.isfinite(y).sum(2)
        cell = np.where(n > 0, np.nansum(y, 2) / np.maximum(n, 1), 0.0)
        within, free = np.nansum((y - cell[..., None]) ** 2), np.maximum(n - 1, 0).sum()
        full = (n > 0).all(1)
        l, e = int(full.sum()), y.shape[1]
        if l < 2:
            raise ValueError("a partner needs two lines with a yield at every site")
        cell, r = cell[full], 1 / np.mean(1 / n[full])
        inter = cell - cell.mean(0) - cell.mean(1, keepdims=True) + cell.mean()
        df = (l - 1) * (e - 1)
        parts.append(np.array([within, free, r * (inter**2).sum(), df, df * r]))
    total = unmask_sum([mask(n, x, keys[n], "variances") for n, x in zip(names, parts)])
    error = total[0] / total[1]
    ge = max(0.0, (total[2] - total[3] * error) / total[4])
    return {"error": float(error), "interaction": float(ge)}
