"""The configure chat's openai.list_models with the real OpenAI, when asked for.

Set AIMM_OPENAI_LIVE=1 and OPENAI_API_KEY; the test is skipped otherwise. It only lists the
models the key may use.
"""

from __future__ import annotations

import os

import pytest

from aimm_openai import OpenAIBackend

# read before the fixtures clear the environment
KEY = os.environ.get("OPENAI_API_KEY")
LIVE = os.environ.get("AIMM_OPENAI_LIVE") and KEY


@pytest.mark.live
@pytest.mark.skipif(not LIVE, reason="set AIMM_OPENAI_LIVE=1 and OPENAI_API_KEY")
def test_list_models_live() -> None:
    (tool,) = OpenAIBackend.configure_tools("openai")
    result = tool["run"]({"api_key": KEY}, match="gpt")
    assert result["service"] == "OpenAI" and result["models"]
    assert all("gpt" in m for m in result["models"])
    print(f"\n{len(result['models'])} models, e.g. {result['models'][:5]}")
