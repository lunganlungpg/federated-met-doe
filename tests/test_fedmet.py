import itertools

import numpy as np
import pytest

import fedmet as F


def network(seed=0, partners=4, shared=10, bridges=3, zones=True):
    r, out = np.random.default_rng(seed), []
    for i in range(partners):
        sites = [
            F.Site(
                float(r.uniform(0.6, 1.6)),
                int(r.integers(1, 3)),
                bridges,
                r.random(shared) < 0.5 if zones else None,
            )
            for _ in range(2)
        ]
        for s in sites:
            if zones:
                s.allowed[i : i + 2] = True
        out.append(F.Partner(f"P{i}", sites, int(r.integers(4, 12))))
    return out


def test_masks_hide_messages_and_cancel_in_the_sum():
    names = ["a", "b", "c", "d"]
    keys = F.pairwise_keys(names)
    x = {n: np.random.default_rng(i).normal(size=2000) for i, n in enumerate(names)}
    sent = [F.mask(n, x[n], keys[n], "r1") for n in names]
    np.testing.assert_allclose(F.unmask_sum(sent), sum(x.values()), atol=1e-8)
    # a single message looks uniform and is unrelated to its content
    u = sent[0] / 2.0**64
    assert abs(u.mean() - 0.5) < 0.03 and abs(u.std() - 12**-0.5) < 0.02
    assert abs(np.corrcoef(u, x["a"])[0, 1]) < 0.08
    # a new round gives new masks, and a missing message spoils the sum
    assert not np.any(F.mask("a", x["a"], keys["a"], "r2") == sent[0])
    assert np.abs(F.unmask_sum(sent[:3]) - (x["a"] + x["b"] + x["c"])).max() > 1e3
    with pytest.raises(ValueError, match="too large"):
        F.mask("a", np.array([1e10]), keys["a"], "r1")


def test_federated_value_equals_the_value_with_all_data():
    for seed in range(6):
        P = network(seed)
        N = F.Network(P, 0.6)
        N.start(10)
        full = F.average_from_full(F.full_information(P, 0.6), 10)
        assert F.average_variance(N.total(), 10) == pytest.approx(full, rel=1e-6)


def test_variance_of_one_pair_from_generalised_least_squares():
    P = network(3)
    F.Network(P, 0.5).start(10)
    # all plots of all sites, line and site as columns, V = error + line-by-site interaction
    rows = []
    at = 10
    for p in P:
        for j, (site, n) in enumerate(zip(p.sites, p.plan)):
            r = np.zeros(10 + sum(q.own_lines for q in P), int)
            r[:10], r[at : at + p.own_lines] = n, site.own_reps
            rows += [(i, f"{p.name}{j}", site.sd) for i in np.where(r)[0] for _ in range(r[i])]
        at += p.own_lines
    line = np.array([x[0] for x in rows])
    site = np.unique([x[1] for x in rows], return_inverse=True)[1]
    sd = np.array([x[2] for x in rows])
    cell = np.unique(line * 100 + site, return_inverse=True)[1]
    V = np.diag(sd**2) + 0.25 * (cell[:, None] == cell[None])
    X = np.hstack([np.eye(at)[line], np.eye(site.max() + 1)[site]])
    G = np.linalg.pinv(X.T @ np.linalg.solve(V, X), rcond=1e-10, hermitian=True)
    l = np.zeros(len(G))
    l[10], l[at - 1] = 1, -1  # own lines of the first and the last partner
    C = np.linalg.pinv(F.full_information(P, 0.5), rcond=1e-10, hermitian=True)
    m = l[:at]
    assert m @ C @ m == pytest.approx(l @ G @ l, rel=1e-6)


def test_best_change_is_the_best_of_all():
    P = network(1, bridges=2)
    N = F.Network(P, 0.6)
    N.start(10)
    total = N.total()
    plan, value = F.best_change(P[0], total, 0.6)
    keep, best = P[0].plan.copy(), np.inf
    for j, to in itertools.product(range(2), repeat=2):
        for out, new in itertools.product(range(10), repeat=2):
            if keep[j, out] and P[0].sites[to].allowed[new]:
                P[0].plan = keep.copy()
                P[0].plan[j, out] -= 1
                P[0].plan[to, new] += 1
                best = min(best, F.value_of(P, 0.6))
    assert value == pytest.approx(best, rel=1e-6)
    P[0].plan = plan
    assert F.value_of(P, 0.6) == pytest.approx(value, rel=1e-6)


def test_design_improves_and_respects_the_limits():
    P = network(2)
    r = F.Network(P, 0.6).design(10, rounds=30)
    assert np.all(np.diff(r.history) < 0)
    assert r.history[-1] == pytest.approx(F.value_of(P, 0.6), rel=1e-6)
    for p in P:
        assert p.plan.sum() == sum(s.bridge_plots for s in p.sites)
        for s, n in zip(p.sites, p.plan):
            assert not np.any(n[~s.allowed])


def test_common_checks_are_nearly_optimal_without_restrictions():
    for seed in range(4):
        P = network(seed, zones=False)
        rule = F.value_of(F.with_rule(P_with_plan(P), 10, "common checks"), 0.6)
        best = F.Network(P, 0.6).design(10, rounds=60).history[-1]
        assert rule < 1.03 * best


def P_with_plan(P):
    F.Network(P, 0.6).start(10)
    return P


def test_coarse_classes_and_pooled_variances():
    p = network(0)[0].coarse((0.8, 1.2))
    assert {s.sd for s in p.sites} <= {0.8, 1.2}
    rng = np.random.default_rng(0)
    past = []
    for lines, sites in ((40, 6), (30, 8), (50, 5)):
        ge = 0.7 * rng.normal(size=(lines, sites, 1))
        past.append(rng.normal(size=(lines, 1, 1)) + ge + 1.1 * rng.normal(size=(lines, sites, 3)))
    v = F.pooled_variances(past)
    assert v["error"] == pytest.approx(1.21, rel=0.1)
    assert v["interaction"] == pytest.approx(0.49, rel=0.2)


def test_names_must_differ():
    P = network(0)
    P[1].name = P[0].name
    with pytest.raises(ValueError, match="different names"):
        F.Network(P, 0.5)


def test_missing_plots_in_past_trials():
    """One lost plot used to give an error variance of minus thirteen million."""
    rng = np.random.default_rng(6)
    past = []
    for r in (2, 3, 4):
        y = (
            rng.normal(0, 0.7, (40, 9, 1))
            + rng.normal(0, 1.2, (40, 9, r))
            + rng.normal(size=(9, 1))
        )
        past.append(y)
    whole = F.pooled_variances(past)
    gaps = [np.where(rng.random(y.shape) < 0.05, np.nan, y) for y in past]
    v = F.pooled_variances(gaps)
    assert v["error"] == pytest.approx(whole["error"], rel=0.06) == pytest.approx(1.44, rel=0.1)
    assert v["interaction"] == pytest.approx(whole["interaction"], rel=0.15)


def test_unequal_cells_do_not_bias_the_interaction():
    rng = np.random.default_rng(7)
    lost = rng.random((6, 5, 4)) < 0.4
    lost[..., 0] = False  # every cell keeps at least one plot
    y = rng.normal(0, 1, (3000, 6, 5, 1)) + rng.normal(0, 2, (3000, 6, 5, 4))
    v = [F.pooled_variances([np.where(lost, np.nan, x)] * 2) for x in y]
    assert np.mean([x["error"] for x in v]) == pytest.approx(4, rel=0.03)
    # negative estimates are set to 0, which adds a little
    assert np.mean([x["interaction"] for x in v]) == pytest.approx(1, abs=0.12)


def test_missing_values_cannot_be_masked():
    keys = F.pairwise_keys(["a", "b"])
    with pytest.raises(ValueError, match="missing"):
        F.mask("a", np.array([1.0, np.nan]), keys["a"], "x")
