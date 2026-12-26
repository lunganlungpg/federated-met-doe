# Methods

## Model

Line $i$ at site $j$ with $r_{ij}$ plots has the mean

$$\bar y_{ij} = \mu_j + g_i + (ge)_{ij} + \bar e_{ij}, \qquad w_{ij} = \left(\sigma_{ge}^2 + \sigma_j^2/r_{ij}\right)^{-1},$$

with fixed site effects $\mu_j$ and fixed line effects $g_i$. $w_{ij}$ is the precision of this mean, and 0 if the line does not grow there. After eliminating the sites the lines have the information matrix

$$C = \sum_j \left( \operatorname{diag}(w_j) - \frac{w_j w_j^\top}{\mathbf 1^\top w_j} \right).$$

$C$ is a sum over sites. That is what makes a federated calculation possible.

The criterion is the average variance of $\hat g_i - \hat g_{i'}$ over all pairs of own lines in the network. Shared lines are tools and are not counted.

## What a partner sends

Shared lines have the index $s$, own lines of partner $q$ the index $p$. Nobody else grows its own lines, so the partner can eliminate them at home:

$$K_q = C_{sp} C_{pp}^{-1}, \qquad S_q = C_{ss} - K_q C_{ps}, \qquad M_q = K_q K_q^\top, \qquad k_q = K_q \mathbf 1,$$

together with $\operatorname{tr} C_{pp}^{-1}$, $\mathbf 1^\top C_{pp}^{-1} \mathbf 1$ and the number $p_q$ of its lines. With the sums $S, M, k, a, b, p$ over all partners and $G = S^-$ the criterion is

$$\frac{2}{p(p-1)} \left[ p\left(a + \operatorname{tr}(GM)\right) - b - k^\top G k \right] .$$

This follows from the inverse of a partitioned matrix: own lines of the partners $q$ and $q'$ have the block $K_q^\top G K_{q'}$, plus $C_{pp}^{-1}$ if $q = q'$. All own lines of a partner are treated alike, so $C_{pp} = aI - bJ$, and all terms have a closed form. A ridge of $10^{-4}$ makes unconnected networks very bad instead of undefined.

## Rounds

1. Every site starts with its most widely adapted shared lines. This plan is public.
2. The sum of all contributions is formed and published.
3. Three partners are drawn. Each subtracts its own contribution from the sum, tries every move of one of its bridge plots (another line, or its other site), and so knows the exact criterion for each move. It takes the best.
4. A new sum shows whether the three moves together help. If not, they are taken back.
5. The search stops after ten rounds in a row without improvement (twice the number of partners).

## Secure sum

Numbers are rounded to multiples of $2^{-32}$ and treated as integers modulo $2^{64}$. For every pair of partners and every round a mask is derived from their key with SHAKE-256. One partner adds it, the other subtracts it. A masked message is uniformly distributed for anyone without the keys, and the masks cancel in the sum.

## Threat model

| Who | Learns |
| --- | --- |
| Server, honest but curious | plans of the bridges, sums over all partners, and everything that can be calculated from them |
| Other partners | the same, and by subtraction the sum over all others |
| Server and all but one partner together | the contribution of the remaining partner |
| Outsiders who see the messages | nothing |

**The sum itself is informative.** It contains about $s^2$ numbers and depends on few unknowns: one SD per site and one number of lines per partner. `examples/run.py` fits them by nonlinear least squares from six random starts. With exact SDs the fit finds them, apart from sites that carry the same bridges and can be mixed up. If only one partner changes its plan in a round, the difference of two sums belongs to it alone. This is why at least three change together, but the attack above does not even need the differences.

**Protection.** `Partner.coarse` replaces every SD by the nearest of a few classes before anything is sent. The attacker then finds the class. The design is made with the wrong weights, which costs 0.1 % on average when the plan is judged with the true SDs.

Yields are never sent. The variance components come from $\sum$ of squares and degrees of freedom, again as secure sums. Many repeated estimates on slightly different data could still leak information. A formal guarantee needs differential privacy, which is not included.

## The study

Five institutions lie along a gradient from 0 to 1 with two sites each. Each of 16 shared lines grows in an interval with a random centre and a half width between 0.12 and 0.30. Error SDs are uniform between 0.6 and 1.6, the interaction SD is 0.5, own lines have one plot per site. A network counts as unconnected if the average variance exceeds 20.

## Checks

- The federated value equals the value from the full matrix of all lines, and one variance equals generalised least squares on all single plots.
- `best_change` finds the best of all possible moves.
- Masked messages are uniform and unrelated to their content; a missing partner spoils the sum.
- Without growing zones common checks are within 3 % of the design.
- Pooled variances recover the values used to simulate past trials.
