"""0.45.0 R1 and R2 on the wire: ``effort`` reaches ``output_config.effort``,
``thinking`` is sent as the value each model accepts, and a combination the
docs answer with 400 never leaves the process. No network: the ``anthropic``
module is the recording fake from ``fakes_effort_thinking``."""
import logging

import pytest

from stapel_agent import checkpoint, services
from stapel_agent.models import PromptSource
from stapel_agent.providers.anthropic import AnthropicProvider
from stapel_agent.providers.base import ProviderError
from stapel_agent.tests.fakes_effort_thinking import EffortFakeProvider, install_fake_anthropic

SCHEMA = {
    "type": "object",
    "properties": {"answer": {"type": "string"}},
    "required": ["answer"],
}


@pytest.fixture
def anthropic_key(settings):
    settings.STAPEL_AGENT = {"ANTHROPIC_API_KEY": "test-key"}


@pytest.fixture
def effort_provider(settings):
    settings.STAPEL_AGENT = {
        "PROVIDERS": {"fake": "stapel_agent.tests.fakes_effort_thinking.EffortFakeProvider"},
        "DEFAULT_PROVIDER": "fake",
    }
    EffortFakeProvider.reset()
    yield EffortFakeProvider
    EffortFakeProvider.reset()


@pytest.mark.django_db
class TestEffortOnTheWire:
    """R1: ``output_config.effort``; omitted means not on the wire at all."""

    def test_effort_omitted_leaves_no_output_config(self, anthropic_key, monkeypatch):
        record = install_fake_anthropic(monkeypatch)
        AnthropicProvider().complete(prompt="p", model="claude-sonnet-5-6")
        assert "output_config" not in record["create_calls"][0]

    def test_effort_is_sent_as_output_config_effort(self, anthropic_key, monkeypatch):
        record = install_fake_anthropic(monkeypatch)
        AnthropicProvider().complete(prompt="p", model="claude-sonnet-5-6", effort="high")
        assert record["create_calls"][0]["output_config"] == {"effort": "high"}

    def test_effort_merges_with_the_schema_format(self, anthropic_key, monkeypatch):
        record = install_fake_anthropic(monkeypatch)
        AnthropicProvider().complete(
            prompt="p", model="claude-sonnet-5-6", schema=SCHEMA, effort="low"
        )
        output_config = record["create_calls"][0]["output_config"]
        assert set(output_config) == {"format", "effort"}
        assert output_config["effort"] == "low"
        assert output_config["format"]["type"] == "json_schema"

    def test_effort_outside_the_five_levels_is_a_provider_error(self, anthropic_key, monkeypatch):
        record = install_fake_anthropic(monkeypatch)
        with pytest.raises(ProviderError) as exc:
            AnthropicProvider().complete(prompt="p", model="claude-sonnet-5-6", effort="extreme")
        assert exc.value.reason == "input"
        assert record["ctor"] is None and record["create_calls"] == []

    def test_effort_the_model_does_not_take_is_refused_before_the_network(self, anthropic_key, monkeypatch):
        record = install_fake_anthropic(monkeypatch)
        with pytest.raises(ProviderError) as exc:
            AnthropicProvider().complete(
                prompt="p", model="claude-haiku-4-5-20251001", effort="low"
            )
        assert "claude-haiku-4-5-20251001" in str(exc.value)
        assert record["ctor"] is None and record["create_calls"] == []

    def test_effort_reaches_a_backend_that_declares_it(self, effort_provider, monkeypatch):
        install_fake_anthropic(monkeypatch)  # not used: the backend is the fake
        result = services.complete(
            "p", "medium", source=PromptSource.OTHER, effort="high", skip_cache=True
        )
        assert result["status"] == "ok"
        assert effort_provider.efforts == ["high"]

    def test_effort_is_ignored_with_a_logged_warning_by_a_backend_without_it(
        self, fake_provider, caplog
    ):
        with caplog.at_level(logging.WARNING):
            result = services.complete(
                "p", "medium", source=PromptSource.OTHER, effort="high", skip_cache=True
            )
        assert result["status"] == "ok"
        assert any("effort" in rec.getMessage() for rec in caplog.records)


class TestThinkingOffOnTheWire:
    """R2: the value each model accepts goes on the wire; the rest is refused early."""

    def test_disabled_on_sonnet_5_5_is_sent_as_between_tools(self, anthropic_key, monkeypatch):
        record = install_fake_anthropic(monkeypatch)
        AnthropicProvider().complete(
            prompt="p", model="claude-sonnet-5-5", thinking="disabled", effort="low"
        )
        assert record["create_calls"][0]["thinking"] == {"type": "between_tools"}

    def test_between_tools_is_accepted_as_an_explicit_value(self, anthropic_key, monkeypatch):
        record = install_fake_anthropic(monkeypatch)
        AnthropicProvider().complete(
            prompt="p", model="claude-sonnet-5-5", thinking="between_tools", effort="high"
        )
        assert record["create_calls"][0]["thinking"] == {"type": "between_tools"}

    def test_between_tools_on_another_model_is_refused_before_the_network(self, anthropic_key, monkeypatch):
        record = install_fake_anthropic(monkeypatch)
        with pytest.raises(ProviderError) as exc:
            AnthropicProvider().complete(
                prompt="p", model="claude-sonnet-5-6", thinking="between_tools"
            )
        assert "claude-sonnet-5-6" in str(exc.value)
        assert record["ctor"] is None and record["create_calls"] == []

    def test_disabled_on_an_always_on_model_is_refused_before_the_network(self, anthropic_key, monkeypatch):
        record = install_fake_anthropic(monkeypatch)
        with pytest.raises(ProviderError) as exc:
            AnthropicProvider().complete(
                prompt="p", model="claude-fable-5-2", thinking="disabled"
            )
        assert "claude-fable-5-2" in str(exc.value)
        assert record["ctor"] is None and record["create_calls"] == []

    def test_disabled_on_haiku_5_5_at_xhigh_is_refused_before_the_network(self, anthropic_key, monkeypatch):
        record = install_fake_anthropic(monkeypatch)
        with pytest.raises(ProviderError) as exc:
            AnthropicProvider().complete(
                prompt="p", model="claude-haiku-5-5", thinking="disabled", effort="xhigh"
            )
        assert "claude-haiku-5-5" in str(exc.value)
        assert record["ctor"] is None

    def test_disabled_on_haiku_5_5_at_high_is_sent_as_disabled(self, anthropic_key, monkeypatch):
        record = install_fake_anthropic(monkeypatch)
        AnthropicProvider().complete(
            prompt="p", model="claude-haiku-5-5", thinking="disabled", effort="high"
        )
        assert record["create_calls"][0]["thinking"] == {"type": "disabled"}

    def test_adaptive_on_haiku_4_5_is_refused_before_the_network(self, anthropic_key, monkeypatch):
        record = install_fake_anthropic(monkeypatch)
        with pytest.raises(ProviderError) as exc:
            AnthropicProvider().complete(
                prompt="p", model="claude-haiku-4-5-20251001", thinking="adaptive"
            )
        assert "claude-haiku-4-5-20251001" in str(exc.value)
        assert record["ctor"] is None

    def test_unknown_thinking_value_message_lists_all_three_values(self, anthropic_key, monkeypatch):
        install_fake_anthropic(monkeypatch)
        with pytest.raises(ProviderError) as exc:
            AnthropicProvider().complete(prompt="p", model="claude-sonnet-5", thinking="off")
        message = str(exc.value)
        assert "between_tools" in message and "disabled" in message and "adaptive" in message


class TestSchemaDeclaresTheFields:
    """R1, R2: the comm function's contract names the new values."""

    def test_llm_complete_schema_declares_effort_with_the_five_levels(self):
        from stapel_agent.functions import COMPLETE_SCHEMA

        assert COMPLETE_SCHEMA["properties"]["effort"]["enum"] == [
            "low", "medium", "high", "xhigh", "max",
        ]

    def test_llm_complete_thinking_enum_has_between_tools(self):
        from stapel_agent.functions import COMPLETE_SCHEMA

        assert COMPLETE_SCHEMA["properties"]["thinking"]["enum"] == [
            "disabled", "adaptive", "between_tools",
        ]


@pytest.mark.django_db
class TestCheckpointKeyCoversEffort:
    """R1: ``effort`` joins the checkpoint key, and a call without it keeps the
    0.44.0 key (no ``effort`` part at all)."""

    def _spy(self, monkeypatch):
        seen = []
        real = checkpoint.call_key

        def spy(surface, **kwargs):
            seen.append(kwargs["parts"])
            return real(surface, **kwargs)

        monkeypatch.setattr(checkpoint, "call_key", spy)
        return seen

    def test_effort_is_a_part_of_the_key_only_when_given(self, effort_provider, monkeypatch):
        seen = self._spy(monkeypatch)
        services.complete("p", "medium", source=PromptSource.OTHER,
                          idempotency_key="job-1", skip_cache=True)
        assert "effort" not in seen[-1]
        services.complete("p", "medium", source=PromptSource.OTHER,
                          idempotency_key="job-2", effort="high", skip_cache=True)
        assert seen[-1]["effort"] == "high"
