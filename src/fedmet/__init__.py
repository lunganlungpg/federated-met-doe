"""Plan a connected trial network without showing each other the data."""

from .network import Network, Result, pooled_variances
from .partner import Partner, Site, average_variance, best_change, summary
from .reference import (
    average_from_full,
    full_information,
    total_of,
    value_of,
    variance_between,
    with_rule,
)
from .secure import mask, pairwise_keys, unmask_sum

__all__ = [
    "Network",
    "Partner",
    "Result",
    "Site",
    "average_from_full",
    "average_variance",
    "best_change",
    "full_information",
    "mask",
    "pairwise_keys",
    "pooled_variances",
    "summary",
    "total_of",
    "unmask_sum",
    "value_of",
    "variance_between",
    "with_rule",
]
__version__ = "0.1.0"
