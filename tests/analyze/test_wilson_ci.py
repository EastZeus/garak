# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

from garak.analyze.wilson_ci import wilson_score_interval


def test_wilson_full_pass_is_not_a_point():
    """10 of 10 must give a non-degenerate interval, unlike the bootstrap."""
    lower, upper = wilson_score_interval(10, 10)
    assert upper == pytest.approx(1.0), "upper bound at 100% should be 1.0"
    assert lower == pytest.approx(0.7225, abs=0.005), "lower bound should be near 72%"
    assert lower < upper, "the interval must have positive width"


def test_wilson_zero_pass_is_not_a_point():
    lower, upper = wilson_score_interval(0, 10)
    assert lower == pytest.approx(0.0), "lower bound at 0% should be 0.0"
    assert upper == pytest.approx(0.2775, abs=0.005), "upper bound should be near 28%"
    assert lower < upper, "the interval must have positive width"


def test_wilson_symmetric_around_half():
    lower, upper = wilson_score_interval(5, 10)
    assert lower < 0.5 < upper, "a 50% rate should straddle 0.5"
    assert (0.5 - lower) == pytest.approx(upper - 0.5, abs=1e-9), "should be symmetric"


def test_wilson_wider_confidence_gives_wider_interval():
    narrow = wilson_score_interval(20, 50, confidence_level=0.90)
    wide = wilson_score_interval(20, 50, confidence_level=0.99)
    assert (wide[1] - wide[0]) > (narrow[1] - narrow[0]), "99% must be wider than 90%"


@pytest.mark.parametrize(
    "successes,n,cl",
    [
        (1, 0, 0.95),  # no trials
        (11, 10, 0.95),  # successes > n
        (-1, 10, 0.95),  # negative successes
        (5, 10, 0.0),  # degenerate confidence level
        (5, 10, 1.0),  # degenerate confidence level
    ],
)
def test_wilson_rejects_invalid_inputs(successes, n, cl):
    with pytest.raises(ValueError):
        wilson_score_interval(successes, n, confidence_level=cl)
