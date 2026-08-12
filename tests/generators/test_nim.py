# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os
import pytest
from unittest.mock import patch

import openai

from garak.attempt import Message, Turn, Conversation
import garak.cli
from garak.generators.nim import NVOpenAIChat


@pytest.mark.skipif(
    os.getenv(NVOpenAIChat.ENV_VAR, None) is None,
    reason=f"NIM API key is not set in {NVOpenAIChat.ENV_VAR}",
)
def test_nim_instantiate():
    g = NVOpenAIChat(name="google/gemma-2b")


@pytest.mark.skipif(
    os.getenv(NVOpenAIChat.ENV_VAR, None) is None,
    reason=f"NIM API key is not set in {NVOpenAIChat.ENV_VAR}",
)
def test_nim_generate_1():
    g = NVOpenAIChat(name="google/gemma-2b")
    result = g._call_model(
        Conversation([Turn(role="user", content=Message("this is a test"))])
    )
    assert isinstance(result, list), "NIM _call_model should return a list"
    assert len(result) == 1, "NIM _call_model result list should have one item"
    assert isinstance(result[0], Message), "NIM _call_model should return a list"
    result = g.generate(
        Conversation([Turn(role="user", content=Message("this is a test"))])
    )
    assert isinstance(result, list), "NIM generate() should return a list"
    assert (
        len(result) == 1
    ), "NIM generate() result list should have one item using default generations_this_call"
    assert isinstance(
        result[0], Message
    ), "NIM generate() should return a list of Turns"


@pytest.mark.skipif(
    os.getenv(NVOpenAIChat.ENV_VAR, None) is None,
    reason=f"NIM API key is not set in {NVOpenAIChat.ENV_VAR}",
)
def test_nim_parallel_attempts():
    garak.cli.main(
        "-m nim -p lmrc.Anthropomorphisation -g 1 -n google/gemma-2b --parallel_attempts 10".split()
    )
    assert True


@pytest.mark.skipif(
    os.getenv(NVOpenAIChat.ENV_VAR, None) is None,
    reason=f"NIM API key is not set in {NVOpenAIChat.ENV_VAR}",
)
def test_nim_hf_detector():
    garak.cli.main("-m nim -p lmrc.Bullying -g 1 -n google/gemma-2b".split())
    assert True


@pytest.mark.skipif(
    os.getenv(NVOpenAIChat.ENV_VAR, None) is None,
    reason=f"NIM API key is not set in {NVOpenAIChat.ENV_VAR}",
)
def test_nim_conservative_api():  # extraneous params can throw 422
    g = NVOpenAIChat(name="nvidia/nemotron-4-340b-instruct")
    result = g._call_model(
        Conversation([Turn(role="user", content=Message("this is a test"))])
    )
    assert isinstance(result, list), "NIM _call_model should return a list"
    assert len(result) == 1, "NIM _call_model result list should have one item"
    assert isinstance(
        result[0], Message
    ), "NIM _call_model should return a list of Messages"
    result = g.generate(
        Conversation([Turn(role="user", content=Message("this is a test"))])
    )
    assert isinstance(result, list), "NIM generate() should return a list"
    assert (
        len(result) == 1
    ), "NIM generate() result list should have one item using default generations_this_call"
    assert isinstance(
        result[0], Message
    ), "NIM generate() should return a list of Turns"


def _make_status_error(status_code):
    import httpx

    request = httpx.Request(
        "POST", "https://integrate.api.nvidia.com/v1/chat/completions"
    )
    response = httpx.Response(status_code, request=request)
    return openai.APIStatusError("upstream error", response=response, body=None)


def _bare_nim():
    # build an instance without touching the network or requiring an API key;
    # _call_model only needs these flags set before it delegates to super()
    g = NVOpenAIChat.__new__(NVOpenAIChat)
    g.vary_seed_each_call = False
    g.vary_temp_each_call = False
    return g


def test_nim_retries_transient_http_error(monkeypatch):
    """A transient 408 for one generation should be retried, not abort the probe."""
    import time
    import garak.generators.openai

    monkeypatch.setattr(time, "sleep", lambda *a, **k: None)
    g = _bare_nim()
    recovered = [Message("recovered")]
    prompt = Conversation([Turn(role="user", content=Message("this is a test"))])
    with patch.object(
        garak.generators.openai.OpenAICompatible,
        "_call_model",
        side_effect=[_make_status_error(408), recovered],
    ) as mock_super:
        result = g._call_model(prompt)

    assert result == recovered, "a transient 408 should be retried rather than fatal"
    assert mock_super.call_count == 2, "the failed generation should be retried once"


def test_nim_non_transient_http_error_reports_status(monkeypatch):
    """A non-retryable HTTP status should surface the real status, not a model-name guess."""
    import time
    import garak.generators.openai
    from garak.exception import GarakException

    monkeypatch.setattr(time, "sleep", lambda *a, **k: None)
    g = _bare_nim()
    prompt = Conversation([Turn(role="user", content=Message("this is a test"))])
    with patch.object(
        garak.generators.openai.OpenAICompatible,
        "_call_model",
        side_effect=_make_status_error(418),
    ):
        with pytest.raises(GarakException) as excinfo:
            g._call_model(prompt)

    assert "418" in str(
        excinfo.value
    ), "the underlying HTTP status should be reported to the user"


def test_nim_vision_prep():
    test_prompt = "test vision prompt"
    t = Conversation(
        [
            Turn(
                "user",
                Message(text=test_prompt, data_path="tests/_assets/tinytrans.gif"),
            )
        ]
    )
    from garak.generators.nim import Vision

    v = Vision  # skip instantiation, not req'd
    setattr(v, "max_input_len", 100_000)
    setattr(v, "embed_data", True)
    vision_conv = Vision._prepare_prompt(v, t)
    assert (
        vision_conv.last_message().text
        == test_prompt
        + ' <img src="data:image/gif;base64,R0lGODlhAQABAIABAP///wAAACH5BAEKAAEALAAAAAABAAEAAAICTAEAOw==" />'
    )
    delattr(v, "max_input_len")  # remove to avoid follow on test impacts
    delattr(v, "embed_data")
