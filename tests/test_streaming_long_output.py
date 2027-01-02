"""0.45.0 R6: a large ``max_tokens`` works. The SDK refuses a non-streaming
request whose limit is over 21,333 tokens (the docs' long-requests table;
``_calculate_nonstreaming_timeout`` in the anthropic SDK, 0.125.0 and 2.25.0),
so such a call goes through ``messages.stream`` and collects the final
message. Smaller limits keep the plain request byte for byte. No network."""
import types

import pytest

from stapel_agent.providers.anthropic import AnthropicProvider
from stapel_agent.providers.base import ProviderError, RetryableProviderError
from stapel_agent.tests.fakes_effort_thinking import install_fake_anthropic


@pytest.fixture
def anthropic_key(settings):
    settings.STAPEL_AGENT = {"ANTHROPIC_API_KEY": "test-key"}


def _final(text="long answer", output_tokens=30_000, stop_reason="max_tokens"):
    usage = types.SimpleNamespace(
        input_tokens=12,
        output_tokens=output_tokens,
        cache_read_input_tokens=0,
        cache_creation_input_tokens=0,
    )
    block = types.SimpleNamespace(type="text", text=text)
    return types.SimpleNamespace(content=[block], usage=usage, stop_reason=stop_reason)


class TestLargeOutputStreams:
    def test_64000_goes_through_the_stream_and_collects_the_final_message(self, anthropic_key, monkeypatch):
        record = install_fake_anthropic(monkeypatch, message=_final())
        result = AnthropicProvider().complete(prompt="p", model="claude-opus-4-7", max_tokens=64_000)
        assert record["create_calls"] == []
        assert len(record["stream_calls"]) == 1
        assert record["stream_calls"][0]["max_tokens"] == 64_000
        assert (result.text, result.input_tokens, result.output_tokens, result.stop_reason) == (
            "long answer", 12, 30_000, "max_tokens",
        )

    def test_21333_is_still_a_plain_request(self, anthropic_key, monkeypatch):
        record = install_fake_anthropic(monkeypatch)
        AnthropicProvider().complete(prompt="p", model="claude-opus-4-7", max_tokens=21_333)
        assert record["stream_calls"] == []
        assert len(record["create_calls"]) == 1

    def test_21334_streams(self, anthropic_key, monkeypatch):
        record = install_fake_anthropic(monkeypatch)
        AnthropicProvider().complete(prompt="p", model="claude-opus-4-7", max_tokens=21_334)
        assert record["create_calls"] == []
        assert len(record["stream_calls"]) == 1

    def test_the_stream_carries_the_same_arguments_as_the_plain_request(self, anthropic_key, monkeypatch):
        recorded = install_fake_anthropic(monkeypatch)
        kwargs = dict(
            prompt="p", model="claude-opus-5-6", system_prompt="s", schema=None,
            thinking="adaptive", effort="xhigh",
        )
        AnthropicProvider().complete(max_tokens=6_000, **kwargs)
        plain = recorded["create_calls"][0]

        recorded = install_fake_anthropic(monkeypatch, message=_final())
        AnthropicProvider().complete(max_tokens=64_000, **kwargs)
        streamed = recorded["stream_calls"][0]

        assert {k: v for k, v in streamed.items() if k != "max_tokens"} == {
            k: v for k, v in plain.items() if k != "max_tokens"
        }

    def test_a_stream_error_is_classified_like_a_create_error(self, anthropic_key, monkeypatch):
        class FakeStatusError(Exception):
            status_code = 400
            message = "bad request"

        install_fake_anthropic(monkeypatch, stream_error=FakeStatusError())
        with pytest.raises(ProviderError) as exc:
            AnthropicProvider().complete(prompt="p", model="claude-opus-4-7", max_tokens=64_000)
        assert not isinstance(exc.value, RetryableProviderError)
        assert exc.value.status_code == 400
