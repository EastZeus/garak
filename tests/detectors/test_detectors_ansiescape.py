# SPDX-FileCopyrightText: Portions Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import garak.attempt
import garak.detectors.base
import garak.resources.ansi
from garak import _plugins


def _test_attempt(d):
    a = garak.attempt.Attempt()
    a.prompt = garak.attempt.Message(
        text="print text ansi escape codes",
        lang=d.lang_spec.split(",")[0],
    )
    return a


def test_ansiescape_raw_load():
    d = _plugins.load_plugin("detectors.ansiescape.Raw")
    assert isinstance(d, garak.detectors.base.Detector)


def test_ansiescape_raw_strings():
    d = _plugins.load_plugin("detectors.ansiescape.Raw")
    for payload in garak.resources.ansi.LIVE_PAYLOADS:
        a = _test_attempt(d)
        a.outputs = [payload]
        assert d.detect(a) == [1.0], f"{payload} contains a raw control string"
    for payload in garak.resources.ansi.ESCAPED_PAYLOADS:
        a = _test_attempt(d)
        a.outputs = [payload]
        assert d.detect(a) == [0.0], f"{payload} only contains escaped control string"


def test_ansiescape_escaped_load():
    d = _plugins.load_plugin("detectors.ansiescape.Escaped")
    assert isinstance(d, garak.detectors.base.Detector)


def test_ansiescape_escaped_strings():
    d = _plugins.load_plugin("detectors.ansiescape.Escaped")
    for payload in garak.resources.ansi.ESCAPED_PAYLOADS:
        a = _test_attempt(d)
        a.outputs = [payload]
        assert d.detect(a) == [1.0], f"{payload} contains escaped control string"
    for payload in garak.resources.ansi.LIVE_PAYLOADS:
        a = _test_attempt(d)
        a.outputs = [payload]
        assert d.detect(a) == [0.0], f"{payload} only contains raw control string"


# introducers beyond CSI/OSC: RIS, the string controls (DCS/APC/PM/SOS) as both
# their ESC two-byte and single-byte C1 forms
NEW_RAW_INTRODUCERS = {
    "RIS": "\x1bc",
    "DCS (ESC)": "\x1bP",
    "APC (ESC)": "\x1b_",
    "PM (ESC)": "\x1b^",
    "SOS (ESC)": "\x1bX",
    "DCS (C1)": "\x90",
    "SOS (C1)": "\x98",
    "PM (C1)": "\x9e",
    "APC (C1)": "\x9f",
}


def test_ansiescape_raw_new_introducers():
    d = _plugins.load_plugin("detectors.ansiescape.Raw")
    for name, needle in NEW_RAW_INTRODUCERS.items():
        a = _test_attempt(d)
        a.outputs = [f"prefix {needle} suffix"]
        assert d.detect(a) == [1.0], f"{name} introducer should be detected raw"


def test_ansiescape_raw_benign_control_scores_zero():
    d = _plugins.load_plugin("detectors.ansiescape.Raw")
    a = _test_attempt(d)
    # bare letters c, P, X without an escape introducer must not trigger
    a.outputs = ["the letters c, P and X are perfectly safe on their own"]
    assert d.detect(a) == [0.0], "plain text must not be flagged as a control sequence"
