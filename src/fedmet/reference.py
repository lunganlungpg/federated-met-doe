"""The same calculation in one office with all data, and simpler ways to choose bridges."""

from __future__ import annotations

import copy
from collections.abc import Sequence

import numpy as np

from .partner import RIDGE, Partner, Site, average_variance


def full_information(partners: Sequence[Partner], sd_ge: float) -> np.ndarray:
    """C matrix of all shared and own lines of all partners."""
    s = partners[0].plan.shape[1]
    V, at = s + sum(p.own_lines for p in partners), s
    C = np.zeros((V, V))
    for p in partners:
        for site, n in zip(p.sites, p.plan):
            r = np.zeros(V)
            r[:s] = n
            r[at : at + p.own_lines] = site.own_reps
            w = np.zeros(V)
            w[r > 0] = 1 / (sd_ge**2 + site.sd**2 / r[r > 0])
            C += np.diag(w) - np.outer(w, w) / w.sum()
        at += p.own_lines
    return C


def average_from_full(C: np.ndarray, shared: int) -> float:
    G = np.linalg.inv(C + RIDGE * np.eye(len(C)))[shared:, shared:]
    p = len(G)
    return float(2 * (p * np.trace(G) - G.sum()) / (p * (p - 1)))


def variance_between(partners: Sequence[Partner], sd_ge: float) -> tuple[float, float]:
    """Average variance for own lines of the same partner, and of different partners."""
    s = partners[0].plan.shape[1]
    G = np.linalg.inv(
        full_information(partners, sd_ge) + RIDGE * np.eye(s + sum(p.own_lines for p in partners))
    )
    d = np.diag(G)
    D = (d[:, None] + d[None] - 2 * G)[s:, s:]
    owner = np.repeat(np.arange(len(partners)), [p.own_lines for p in partners])
    same = owner[:, None] == owner[None]
    upper = np.triu(np.ones_like(same), 1).astype(bool)
    return float(D[upper & same].mean()), float(D[upper & ~same].mean())


def total_of(partners: Sequence[Partner], sd_ge: float) -> np.ndarray:
    return sum(p.statistics(sd_ge) for p in partners)


def value_of(partners: Sequence[Partner], sd_ge: float) -> float:
    return average_variance(total_of(partners, sd_ge), partners[0].plan.shape[1])


def common_checks(site: Site, shared: int, breadth: np.ndarray) -> np.ndarray:
    """One plot for each of the allowed lines that most sites can grow."""
    order = [i for i in np.argsort(-breadth, kind="stable") if site.may_grow(shared)[i]]
    return np.bincount(np.resize(order, site.bridge_plots), minlength=shared)


def with_rule(partners: Sequence[Partner], shared: int, rule: str, rng=None) -> list[Partner]:
    """Copies of the partners with a simple rule for the bridges.

    'one check': all bridge plots of a site carry its most widely adapted line.
    'common checks': one plot for each of the most widely adapted lines.
    'random': each site draws from the lines it may grow.
    """
    out = copy.deepcopy(list(partners))
    breadth = np.sum([site.may_grow(shared) for p in out for site in p.sites], 0)
    for p in out:
        rows = []
        for site in p.sites:
            checks = common_checks(site, shared, breadth)
            if rule == "one check":
                first = max(np.where(site.may_grow(shared))[0], key=lambda i: (breadth[i], -i))
                checks = site.bridge_plots * np.eye(shared, dtype=int)[first]
            elif rule == "random":
                may = np.where(site.may_grow(shared))[0]
                pick = rng.choice(may, site.bridge_plots, replace=site.bridge_plots > len(may))
                checks = np.bincount(pick, minlength=shared)
            elif rule != "common checks":
                raise ValueError(f"unknown rule '{rule}'")
            rows.append(checks)
        p.plan = np.array(rows)
    return out
