"""Worked examples. `python examples/run.py` rewrites results/ and assets/.

--quick runs small versions and does not touch the stored files.
"""

import sys

import figstyle as fs
import numpy as np
from scipy.optimize import least_squares

import fedmet as F

QUICK = "--quick" in sys.argv
if QUICK:
    fs.save = lambda fig, name: fs.plt.close(fig)
    fs.table = lambda name, rows, digits=5: print(name, rows[0])

GE, SHARED = 0.5, 16  # SD of the line-by-site interaction, number of shared lines


def network(seed, bridges=4, zones=True, partners=5):
    """Five institutions with two sites each, along a gradient of climate from 0 to 1."""
    r, out = np.random.default_rng(seed), []
    centre, width = r.uniform(0, 1, SHARED), r.uniform(0.12, 0.3, SHARED)
    for i in range(partners):
        sites = []
        for _ in range(2):
            x = np.clip((i + 0.5) / partners + r.normal(0, 0.08), 0, 1)
            grows = np.abs(centre - x) < width
            grows[np.argmin(np.abs(centre - x))] = True
            sites.append(F.Site(float(r.uniform(0.6, 1.6)), 1, bridges, grows if zones else None))
        out.append(F.Partner(f"I{i + 1}", sites, int(r.integers(8, 30))))
    return out


def rules(repeats):
    rows = []
    for zones in (False, True):
        for b in (2, 4) if QUICK else (1, 2, 3, 4, 6, 8):
            out = []
            for seed in range(repeats):
                P = network(seed, b, zones)
                r = F.Network(P, GE).design(SHARED, rounds=80)
                rng = np.random.default_rng(seed)
                v = [
                    F.value_of(F.with_rule(P, SHARED, k, rng), GE)
                    for k in ("common checks", "one check", "random")
                ]
                within, between = F.variance_between(P, GE)
                out.append([r.history[-1], *v, within, between, len(r.history) - 1, r.messages])
            m = np.array(out)
            broken = lambda x: 100 * np.mean(x > 20)  # noqa: E731
            rows.append(
                dict(zones=zones, bridge_plots_per_site=b, designed=np.median(m[:, 0]), common_checks=np.median(m[:, 1]),
                     one_check=np.median(m[:, 2]), random=np.median(m[:, 3]),
                     extra_variance_common=100 * (np.median(m[:, 1] / m[:, 0]) - 1),
                     disconnected_designed=broken(m[:, 0]), disconnected_common=broken(m[:, 1]), disconnected_random=broken(m[:, 3]),
                     within_partner=np.median(m[:, 4]), between_partners=np.median(m[:, 5]),
                     improvements=np.median(m[:, 6]), messages=np.median(m[:, 7]))
            )  # fmt: skip
    return rows


def attack(partners, total, tries=6):
    """What a curious reader of the published sum can work out: SDs and numbers of own lines.

    He knows the plans and the model, because these are public, and fits the unknowns.
    """
    k = len(partners)

    def miss(t):
        sd, own = np.exp(t[: 2 * k]).reshape(k, 2), np.exp(t[2 * k :])
        x = sum(F.summary(p.plan, sd[i], [1, 1], own[i], GE) for i, p in enumerate(partners))
        return 10 * (x - total)

    low, high = np.r_[np.full(2 * k, 0.3), np.full(k, 2)], np.r_[np.full(2 * k, 3), np.full(k, 80)]
    best = None
    for s in range(tries):
        r = np.random.default_rng(s)
        start = np.r_[r.uniform(np.log(0.6), np.log(1.6), 2 * k), np.log(r.uniform(8, 30, k))]
        q = least_squares(miss, start, bounds=(np.log(low), np.log(high)))
        best = q if best is None or q.cost < best.cost else best
    return np.exp(best.x[: 2 * k]), np.exp(best.x[2 * k :])


def privacy(repeats):
    rows, points = [], []
    for seed in range(repeats):
        for label in ("exact", "three classes"):
            P = network(seed)
            told = P if label == "exact" else [p.coarse() for p in P]
            N = F.Network(told, GE)
            N.design(SHARED, rounds=80)
            sd, own = attack(told, N.total(), 2 if QUICK else 6)
            true = np.array([s.sd for p in P for s in p.sites])
            for p, q in zip(P, told):
                p.plan = q.plan
            rows.append(dict(seed=seed, told=label, largest_error_sd=float(np.abs(sd / true - 1).max()), typical_error_sd=float(np.median(np.abs(sd / true - 1))),
                             own_lines_found=int(np.sum(np.round(own) == [p.own_lines for p in P])), partners=len(P), value=F.value_of(P, GE)))  # fmt: skip
            points += [(label, a, b) for a, b in zip(true, sd)]
    return rows, points


def main():
    table = rules(2 if QUICK else 30)
    fs.table("rules", table, 4)
    rows, points = privacy(1 if QUICK else 20)
    fs.table("attack", rows, 4)
    out = []
    for label in ("exact", "three classes"):
        a = [r for r in rows if r["told"] == label]
        base = [r["value"] for r in rows if r["told"] == "exact"]
        out.append(dict(told=label, typical_error_of_recovered_sd=100 * np.median([r["typical_error_sd"] for r in a]),
                        partners_whose_number_of_lines_was_found=100 * np.mean([r["own_lines_found"] / r["partners"] for r in a]),
                        loss_of_precision=100 * (np.mean([r["value"] / b for r, b in zip(a, base)]) - 1)))  # fmt: skip
    fs.table("privacy", out, 3)

    fig, ax = fs.plt.subplots(1, 2, figsize=(10.5, 3.9), width_ratios=[1.25, 1])
    z = [r for r in table if r["zones"]]
    x = [r["bridge_plots_per_site"] for r in z]
    for key, color, label, style in (
        ("random", fs.GREY, "random shared lines", "x-"),
        ("common_checks", fs.ORANGE, "most widely adapted lines", "^-"),
        ("designed", fs.BLUE, "designed together", "o-"),
        ("within_partner", fs.GREEN, "lines of the same institution", "--"),
    ):
        ax[0].plot(
            x, [r[key] if r[key] < 20 else np.nan for r in z], style, color=color, label=label, ms=5
        )
    ax[0].set(
        xlabel="bridge plots per site", ylabel="average variance of a comparison", ylim=(0, 6)
    )
    ax[0].set_title("No shared line grows everywhere", fontsize=10)
    ax[0].legend(fontsize=9)
    for label, color, m in (("exact", fs.ORANGE, "o"), ("three classes", fs.BLUE, "s")):
        a = np.array([(p[1], p[2]) for p in points if p[0] == label])
        ax[1].plot(
            a[:, 0],
            a[:, 1],
            m,
            color=color,
            ms=4,
            alpha=0.7,
            label=f"partners used {label}" if label != "exact" else "partners used exact SDs",
        )
    ax[1].plot([0.5, 1.7], [0.5, 1.7], color="#444", lw=0.8)
    ax[1].set(
        xlabel="true error SD of a site",
        ylabel="SD worked out from the published sum",
        xlim=(0.5, 1.7),
        ylim=(0.5, 1.7),
    )
    ax[1].legend(fontsize=9)
    fs.save(fig, "network")


if __name__ == "__main__":
    main()
