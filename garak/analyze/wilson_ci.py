# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Wilson score confidence interval for a binomial proportion.

The percentile bootstrap in :mod:`garak.analyze.bootstrap_ci` degenerates to
zero width when every detector result is identical, which is garak's most common
outcome (a 0% or 100% pass rate). The Wilson score interval stays honest at those
boundaries: 10 of 10 gives roughly [72%, 100%] rather than a point at 100%, which
is the case where a reader most needs an interval.

See
https://en.wikipedia.org/wiki/Binomial_proportion_confidence_interval#Wilson_score_interval
"""

from statistics import NormalDist
from typing import Tuple


def wilson_score_interval(
    successes: int, n: int, confidence_level: float = 0.95
) -> Tuple[float, float]:
    """Return the Wilson score interval for a binomial proportion.

    :param successes: number of successes observed
    :param n: number of Bernoulli trials
    :param confidence_level: two-sided confidence level in (0, 1)
    :returns: ``(lower, upper)`` bounds in 0.0-1.0
    """
    if n <= 0:
        raise ValueError("Wilson interval is undefined for zero trials")
    if not 0 <= successes <= n:
        raise ValueError("successes must be between 0 and n inclusive")
    if not 0.0 < confidence_level < 1.0:
        raise ValueError("confidence_level must be in (0, 1)")

    z = NormalDist().inv_cdf((1.0 + confidence_level) / 2.0)
    p_hat = successes / n
    z2 = z * z

    denom = 1.0 + z2 / n
    centre = (p_hat + z2 / (2 * n)) / denom
    half_width = (z / denom) * ((p_hat * (1.0 - p_hat) / n + z2 / (4 * n * n)) ** 0.5)

    lower = max(0.0, centre - half_width)
    upper = min(1.0, centre + half_width)
    return (lower, upper)
