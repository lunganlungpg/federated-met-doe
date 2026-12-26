![federated-met-doe](assets/banner.svg)

[![tests](https://github.com/lunganlungpg/federated-met-doe/actions/workflows/tests.yml/badge.svg)](https://github.com/lunganlungpg/federated-met-doe/actions/workflows/tests.yml)

Breeders, institutes and farms want to compare their varieties across all sites, but nobody wants to hand over yield data. The comparisons only work if some shared varieties grow at several sites and connect them. This package chooses these bridges in rounds: every partner calculates at home and sends masked numbers, and the server sees nothing but their sum.

**[Connect five institutions in the browser](https://lunganlungpg.github.io/federated-met-doe/)** · [Maths and threat model](docs/methods.md)

![Precision by bridge plots, and what the published sum reveals](assets/network.svg)

## Quick start

```bash
git clone https://github.com/lunganlungpg/federated-met-doe
cd federated-met-doe
pip install -e ".[dev]"
pytest
python examples/run.py      # rebuilds results/ and assets/ (about 4 minutes)
```

```python
import numpy as np
import fedmet as F

cold = np.arange(12) < 7  # which of 12 shared lines may grow at a site
warm = np.arange(12) > 4
partners = [
    F.Partner("North", [F.Site(sd=0.9, bridge_plots=3, allowed=cold)], own_lines=20),
    F.Partner("Middle", [F.Site(sd=1.3, bridge_plots=3)], own_lines=12),
    F.Partner("South", [F.Site(sd=0.7, bridge_plots=3, allowed=warm)], own_lines=25),
]
net = F.Network([p.coarse() for p in partners], sd_ge=0.5)  # SDs rounded to three classes
result = net.design(shared=12)
print(result.plans["Middle"])  # plots of each shared line
print(result.history)  # average variance of a comparison after each improvement
```

`pooled_variances` estimates the error and interaction variance from past trials of all partners. Each partner sends only masked sums of squares.

## What came out

30 random networks of five institutions with two sites each and 8 to 29 own lines per institution. The numbers are medians of the average variance of a comparison between own lines.

**No shared line grows everywhere** (growing zones along a climate gradient):

| Bridge plots per site | Designed together | Most widely adapted lines | Random lines | Networks left unconnected: designed, widely adapted, random |
| ---: | ---: | ---: | ---: | --- |
| 1 | 3.50 | not connected | not connected | 13 %, 73 %, 100 % |
| 2 | **2.51** | 3.17 | not connected | 7 %, 37 %, 53 % |
| 3 | **2.23** | 2.59 | 3.66 | 7 %, 20 %, 17 % |
| 4 | **2.05** | 2.26 | 2.60 | 7 %, 13 %, 10 % |
| 8 | **1.84** | 1.95 | 2.08 | 7 %, 7 %, 7 % |

**Every shared line grows everywhere:**

| Bridge plots per site | Designed together | The same checks at all sites | One check, repeated |
| ---: | ---: | ---: | ---: |
| 2 | 1.995 | 1.998 | 2.102 |
| 4 | 1.717 | 1.718 | 1.873 |
| 8 | 1.578 | 1.579 | 1.759 |

- **If the same checks can grow everywhere, use them and stop.** The design gains less than 1 %. Take as many *different* checks as you have bridge plots; repeating one check wastes them.
- **The design is needed when no line fits all sites.** Then habit leaves up to a third of the networks unconnected with two bridge plots, and costs 11 to 20 % in variance where it does connect. Some networks (7 %) cannot be connected at all with the given lines.
- **Federated is exact.** The masked calculation gives the same value as one office with all data (tested to 1 in a million). It took 65 to 125 messages in total.

**What does the server learn?** We attacked our own protocol. The plans and the model are public, so a curious reader can fit the unknown error SDs and numbers of lines to the published sum:

| Partners calculate with | Typical error of the SD that the attacker finds | Number of own lines found | Loss of precision |
| --- | ---: | ---: | ---: |
| exact SDs | **0.000001 %** | 100 % | – |
| three classes (0.7, 1.0, 1.4) | 8 % | 98 % | 0.13 % |

- **Secure sums hide the messages, not what follows from the total.** Raw yields never leave a partner. But with exact SDs the sum gives away how precise every site is.
- **Rough classes are the better protection and cost almost nothing.** The number of own lines stays visible.

```mermaid
sequenceDiagram
  participant A as Partner A
  participant S as Server
  participant B as Partners B, C, ...
  Note over A,B: each pair shares a secret key
  A->>S: own statistics + masks
  B->>S: own statistics − masks
  S-->>A: sum (masks cancel)
  S-->>B: sum (masks cancel)
  Note over A,B: three partners look for a better bridge at home
  A->>S: new masked statistics
  B->>S: new masked statistics
```

## Limits

- **This is a demonstration of the statistics, not audited cryptography.** The keys are created in one process. Real partners must exchange them themselves. All partners must answer in every round, and two partners who work together with the server can unmask more.
- All partners must agree on one interaction SD. Interactions are independent between sites; correlated environments need another model.
- Own lines of a partner grow at all its sites with equal numbers of plots.
- The search moves one bridge plot at a time and may stop in a local optimum.

## References

- Bonawitz, K. et al. (2017). Practical secure aggregation for privacy-preserving machine learning. *Proceedings of ACM CCS*, 1175–1191.
- Eccleston, J. A. and Hedayat, A. (1974). On the theory of connected designs: characterization and optimality. *Annals of Statistics* 2, 1238–1255.
- Smith, A. B., Cullis, B. R. and Thompson, R. (2005). The analysis of crop cultivar breeding and evaluation trials: an overview of current mixed model approaches. *Journal of Agricultural Science* 143, 449–462.

MIT licence. To cite, see [CITATION.cff](CITATION.cff).
