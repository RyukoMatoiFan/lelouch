import os
from types import SimpleNamespace
from unittest.mock import call, patch

import pytest

from lelouch.config import Config
from lelouch.llm_client import LLMClient, _detect_env_var


def reply(content):
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])


@patch("litellm.completion", return_value=reply("ok"))
def test_independent_credentials(complete):
    cfg = Config()
    cfg.llm.api_key, cfg.llm.vision_api_key = "text", "vision"
    cfg.llm.api_base, cfg.llm.vision_api_base = "https://text.invalid", "https://vision.invalid"
    before = dict(os.environ)
    client = LLMClient(cfg, retries=0)
    client.generate("hello")
    client.generate_with_images("hello", [])
    unchanged = before == dict(os.environ)
    assert unchanged
    for item, name in zip(complete.call_args_list, ("text", "vision")):
        assert item.kwargs["api_key"] == name
        assert item.kwargs["api_base"] == f"https://{name}.invalid"
    assert _detect_env_var("gemini-test") == "GEMINI_API_KEY"
    assert _detect_env_var("grok-test") == "XAI_API_KEY"


@pytest.mark.parametrize("response", [reply(None), SimpleNamespace(choices=[])])
def test_empty(response):
    client = LLMClient(Config(), retries=0)
    with patch("litellm.completion", return_value=response):
        for method, args in [(client.generate, ["q"]), (client.generate_json, ["q"]),
                             (client.generate_with_images, ["q", []]), (client.generate_with_tools, [[], []])]:
            with pytest.raises(RuntimeError, match="LLM"):
                method(*args)


@patch("time.sleep")
@patch("litellm.completion", side_effect=[RuntimeError("429"), TimeoutError(), reply("{}")])
def test_backoff(complete, sleep):
    assert LLMClient(Config()).generate_json("q") == {}
    assert sleep.call_args_list == [call(1), call(2)]
