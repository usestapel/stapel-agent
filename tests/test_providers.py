"""Provider tests — mocked HTTP, subprocess and SDK; no network, no CLI."""
import json
import subprocess
import sys
import types

import pytest

from stapel_agent.providers.anthropic import AnthropicProvider
from stapel_agent.providers.base import (
    LlmProvider,
    ProviderError,
    ProviderResult,
    ProviderTimeout,
)
from stapel_agent.providers.claude_cli import ClaudeCodeCLIProvider
from stapel_agent.providers.openai_compat import OpenAICompatProvider


class TestBase:
    def test_provider_result_defaults(self):
        result = ProviderResult(text="hi")
        assert (
            result.input_tokens,
            result.output_tokens,
            result.thinking_tokens,
            result.cache_read_tokens,
            result.cache_write_tokens,
        ) == (0, 0, 0, 0, 0)

    def test_default_resolve_model_passthrough(self):
        class P(LlmProvider):
            def complete(self, *, prompt, model, system_prompt=None):
                return ProviderResult(text="")

        assert P().resolve_model("small", "some-model") == "some-model"

    def test_default_base_url_is_empty(self):
        """A fixed-endpoint backend (Anthropic SDK, the CLI provider) has no
        configurable base URL — the default must say so, not guess."""

        class P(LlmProvider):
            def complete(self, *, prompt, model, system_prompt=None):
                return ProviderResult(text="")

        assert P().base_url() == ""
        assert P.base_url() == ""


class TestOpenAICompat:
    @pytest.fixture
    def configured(self, settings):
        settings.STAPEL_AGENT = {
            "OPENAI_COMPAT_BASE_URL": "https://api.example.test/v1/",
            "OPENAI_COMPAT_API_KEY": "sk-test",
            "OPENAI_COMPAT_MODELS": {"small": "gpt-4o-mini"},
        }
        return settings

    def _mock_post(self, monkeypatch, payload=None, status_code=200, exc=None):
        captured = {}

        class FakeResponse:
            def __init__(self):
                self.status_code = status_code
                self.text = json.dumps(payload or {})

            def json(self):
                return payload

        def fake_post(url, json=None, headers=None, timeout=None, proxies=None):
            if exc is not None:
                raise exc
            captured.update(url=url, json=json, headers=headers, timeout=timeout)
            return FakeResponse()

        monkeypatch.setattr(
            "stapel_agent.providers.openai_compat.requests.post", fake_post
        )
        return captured

    def test_success_and_usage_mapping(self, configured, monkeypatch):
        captured = self._mock_post(
            monkeypatch,
            payload={
                "choices": [{"message": {"content": "bonjour"}}],
                "usage": {
                    "prompt_tokens": 7,
                    "completion_tokens": 3,
                    "completion_tokens_details": {"reasoning_tokens": 2},
                },
            },
        )
        result = OpenAICompatProvider().complete(
            prompt="hello", model="gpt-4o-mini", system_prompt="be brief"
        )
        assert result.text == "bonjour"
        assert result.input_tokens == 7
        assert result.output_tokens == 3
        assert result.thinking_tokens == 2
        assert captured["url"] == "https://api.example.test/v1/chat/completions"
        assert captured["headers"]["Authorization"] == "Bearer sk-test"
        assert captured["json"]["model"] == "gpt-4o-mini"
        assert captured["json"]["messages"] == [
            {"role": "system", "content": "be brief"},
            {"role": "user", "content": "hello"},
        ]

    def test_no_reasoning_tokens_detail(self, configured, monkeypatch):
        self._mock_post(
            monkeypatch,
            payload={
                "choices": [{"message": {"content": "x"}}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1},
            },
        )
        result = OpenAICompatProvider().complete(prompt="p", model="m")
        assert result.thinking_tokens == 0

    def test_resolve_model_by_size_with_fallback(self, configured):
        provider = OpenAICompatProvider()
        assert provider.resolve_model("small", "claude-haiku") == "gpt-4o-mini"
        assert provider.resolve_model("large", "claude-opus") == "claude-opus"

    def test_base_url_reads_the_configured_endpoint(self, configured):
        """Read by pricing.cost_fields (via services._usage) to tell an
        aggregator endpoint from a direct one — trailing slash stripped the
        same way ``complete()`` strips it before building the request URL."""
        assert OpenAICompatProvider().base_url() == "https://api.example.test/v1"
        assert OpenAICompatProvider.base_url() == "https://api.example.test/v1"

    def test_base_url_is_empty_when_unconfigured(self, settings):
        settings.STAPEL_AGENT = {"OPENAI_COMPAT_BASE_URL": ""}
        assert OpenAICompatProvider().base_url() == ""

    def test_unconfigured_base_url(self, settings):
        settings.STAPEL_AGENT = {"OPENAI_COMPAT_BASE_URL": ""}
        with pytest.raises(ProviderError, match="OPENAI_COMPAT_BASE_URL"):
            OpenAICompatProvider().complete(prompt="p", model="m")

    def test_http_error(self, configured, monkeypatch):
        self._mock_post(monkeypatch, payload={"error": "nope"}, status_code=500)
        with pytest.raises(ProviderError, match="HTTP 500"):
            OpenAICompatProvider().complete(prompt="p", model="m")

    def test_timeout(self, configured, monkeypatch):
        import requests

        self._mock_post(monkeypatch, exc=requests.Timeout("slow"))
        with pytest.raises(ProviderTimeout):
            OpenAICompatProvider().complete(prompt="p", model="m")

    def test_connection_error(self, configured, monkeypatch):
        import requests

        self._mock_post(monkeypatch, exc=requests.ConnectionError("refused"))
        with pytest.raises(ProviderError, match="unreachable"):
            OpenAICompatProvider().complete(prompt="p", model="m")

    def test_malformed_body(self, configured, monkeypatch):
        self._mock_post(monkeypatch, payload={"choices": []})
        with pytest.raises(ProviderError, match="Unexpected response"):
            OpenAICompatProvider().complete(prompt="p", model="m")


class TestClaudeCodeCLI:
    def _mock_run(self, monkeypatch, *, stdout="", stderr="", returncode=0, exc=None):
        captured = {}

        def fake_run(args, capture_output=None, text=None, timeout=None, cwd=None):
            captured.update(
                args=args, capture_output=capture_output, text=text,
                timeout=timeout, cwd=cwd,
            )
            if exc is not None:
                raise exc
            return types.SimpleNamespace(
                returncode=returncode, stdout=stdout, stderr=stderr
            )

        monkeypatch.setattr(
            "stapel_agent.providers.claude_cli.subprocess.run", fake_run
        )
        return captured

    def test_success_json(self, monkeypatch):
        import tempfile

        captured = self._mock_run(
            monkeypatch,
            stdout=json.dumps(
                {
                    "type": "result",
                    "subtype": "success",
                    "is_error": False,
                    "result": '{"ok": true}',
                    "usage": {
                        "input_tokens": 11,
                        "output_tokens": 6,
                        "cache_creation_input_tokens": 4,
                        "cache_read_input_tokens": 9,
                    },
                }
            ),
        )
        result = ClaudeCodeCLIProvider().complete(
            prompt="hi", model="claude-sonnet-5", system_prompt="sys"
        )
        assert result.text == '{"ok": true}'
        assert result.input_tokens == 11
        assert result.output_tokens == 6
        assert result.cache_write_tokens == 4
        assert result.cache_read_tokens == 9
        assert captured["args"] == [
            "claude", "-p", "hi",
            "--model", "claude-sonnet-5",
            "--output-format", "json",
            "--system-prompt", "sys",
        ]
        assert captured["cwd"] == tempfile.gettempdir()
        assert captured["timeout"] == 120

    def test_no_system_prompt_flag_when_absent(self, monkeypatch):
        captured = self._mock_run(monkeypatch, stdout="{}")
        ClaudeCodeCLIProvider().complete(prompt="hi", model="m")
        assert "--system-prompt" not in captured["args"]

    def test_non_json_stdout_is_plain_text(self, monkeypatch):
        self._mock_run(monkeypatch, stdout="plain text answer\n")
        result = ClaudeCodeCLIProvider().complete(prompt="hi", model="m")
        assert result.text == "plain text answer"
        assert result.input_tokens == 0

    def test_non_dict_json_stdout_is_plain_text(self, monkeypatch):
        self._mock_run(monkeypatch, stdout='[1, 2, 3]')
        result = ClaudeCodeCLIProvider().complete(prompt="hi", model="m")
        assert result.text == "[1, 2, 3]"

    def test_is_error_result(self, monkeypatch):
        self._mock_run(
            monkeypatch,
            stdout=json.dumps({"is_error": True, "result": "rate limited"}),
        )
        with pytest.raises(ProviderError, match="rate limited"):
            ClaudeCodeCLIProvider().complete(prompt="hi", model="m")

    def test_nonzero_exit(self, monkeypatch):
        self._mock_run(monkeypatch, returncode=2, stderr="bad flag")
        with pytest.raises(ProviderError, match="bad flag"):
            ClaudeCodeCLIProvider().complete(prompt="hi", model="m")

    def test_timeout(self, monkeypatch):
        self._mock_run(
            monkeypatch, exc=subprocess.TimeoutExpired(cmd="claude", timeout=120)
        )
        with pytest.raises(ProviderTimeout):
            ClaudeCodeCLIProvider().complete(prompt="hi", model="m")

    def test_cli_not_found_message(self, monkeypatch):
        self._mock_run(monkeypatch, exc=FileNotFoundError("claude"))
        with pytest.raises(
            ProviderError,
            match="claude CLI not found — install it or pick another provider",
        ):
            ClaudeCodeCLIProvider().complete(prompt="hi", model="m")

    @pytest.mark.django_db
    def test_timeout_maps_to_timeout_status_via_service(
        self, settings, monkeypatch
    ):
        from stapel_agent import services
        from stapel_agent.models import PromptLog, PromptStatus

        self._mock_run(
            monkeypatch, exc=subprocess.TimeoutExpired(cmd="claude", timeout=120)
        )
        result = services.complete(
            "hi", "small", provider="claude-code", source="other"
        )
        assert result == {
            "status": "failure",
            "reason": "Execution timed out",
            "failure_class": "provider",
            "provider_reasons": ["timeout"],
            "provider_attempts": [{"provider": "claude-code", "reason": "timeout"}],
        }
        assert PromptLog.objects.get().status == PromptStatus.TIMEOUT


class TestAnthropic:
    @pytest.fixture(autouse=True)
    def _clean_env(self, monkeypatch):
        for name in ("ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_BASE_URL"):
            monkeypatch.delenv(name, raising=False)

    def test_missing_key_is_clear_error(self, settings, monkeypatch):
        monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
        settings.STAPEL_AGENT = {"ANTHROPIC_API_KEY": ""}
        with pytest.raises(ProviderError, match="API key not configured"):
            AnthropicProvider().complete(prompt="p", model="m")

    def test_empty_key_and_token_are_refused(self, settings, monkeypatch):
        monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
        monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
        settings.STAPEL_AGENT = {
            "ANTHROPIC_API_KEY": "", "ANTHROPIC_AUTH_TOKEN": "",
        }
        assert AnthropicProvider.configuration_error() is not None
        with pytest.raises(ProviderError, match="not configured"):
            AnthropicProvider().complete(prompt="p", model="m")

    def test_api_key_path_is_unchanged(self, settings, monkeypatch):
        settings.STAPEL_AGENT = {"ANTHROPIC_API_KEY": "sk-ant-test"}
        captured = self._fake_sdk(monkeypatch)
        AnthropicProvider().complete(prompt="p", model="m")
        assert captured["ctor"] == {"api_key": "sk-ant-test"}

    def test_auth_token_builds_bearer_client_with_oauth_beta(
        self, settings, monkeypatch
    ):
        settings.STAPEL_AGENT = {
            "ANTHROPIC_AUTH_TOKEN": "sk-ant-oat01-x",
            "ANTHROPIC_BASE_URL": "https://proxy.example/anthropic",
        }
        monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
        assert AnthropicProvider.configuration_error() is None
        captured = self._fake_sdk(monkeypatch)
        AnthropicProvider().complete(prompt="p", model="m")
        assert captured["ctor"] == {
            "auth_token": "sk-ant-oat01-x",
            "base_url": "https://proxy.example/anthropic",
            "default_headers": {"anthropic-beta": "oauth-2025-04-20"},
        }

    def test_token_wins_and_vision_uses_the_same_client(
        self, settings, monkeypatch
    ):
        from stapel_agent.images.base import ImageRef
        settings.STAPEL_AGENT = {
            "ANTHROPIC_API_KEY": "sk-ant-test",
            "ANTHROPIC_AUTH_TOKEN": "sk-ant-oat01-x",
        }
        captured = self._fake_sdk(monkeypatch)
        AnthropicProvider().complete(
            prompt="p", model="m",
            images=[ImageRef(url="https://x/y.png")],
            schema={"type": "object"},
        )
        assert captured["ctor"]["auth_token"] == "sk-ant-oat01-x"
        assert "api_key" not in captured["ctor"]
        assert "base_url" not in captured["ctor"]
        assert "output_config" in captured["create_kwargs"]

    def _alias_sdk(self, monkeypatch, listing):
        captured = self._fake_sdk(monkeypatch)
        sdk = sys.modules["anthropic"]
        orig = sdk.Anthropic

        class Models:
            calls = 0

            def list(self, **kw):
                Models.calls += 1
                if isinstance(listing, Exception):
                    raise listing
                return [types.SimpleNamespace(id=i, created_at=c) for i, c in listing]

        class WithModels(orig):
            def __init__(self, **kw):
                super().__init__(**kw)
                self.models = Models()

        sdk.Anthropic = WithModels
        captured["models"] = Models
        return captured

    def test_family_alias_picks_newest_and_is_cached(self, settings, monkeypatch):
        from django.core.cache import cache
        cache.clear()
        settings.STAPEL_AGENT = {"ANTHROPIC_API_KEY": "sk-ant-test"}
        captured = self._alias_sdk(monkeypatch, [
            ("claude-haiku-4-5-20251001", "2025-10-01"),
            ("claude-haiku-5-5", "2026-11-01"),
            ("claude-sonnet-5-5", "2026-12-01"),
        ])
        AnthropicProvider().complete(prompt="p", model="haiku")
        assert captured["create_kwargs"]["model"] == "claude-haiku-5-5"
        AnthropicProvider().complete(prompt="p", model="claude-haiku")
        assert captured["models"].calls == 1

    def test_exact_id_passes_through_without_listing(self, settings, monkeypatch):
        from django.core.cache import cache
        cache.clear()
        settings.STAPEL_AGENT = {"ANTHROPIC_API_KEY": "sk-ant-test"}
        captured = self._alias_sdk(monkeypatch, [])
        AnthropicProvider().complete(prompt="p", model="claude-sonnet-5")
        assert captured["create_kwargs"]["model"] == "claude-sonnet-5"
        assert captured["models"].calls == 0

    def test_failed_listing_falls_back_and_is_not_retried(
        self, settings, monkeypatch
    ):
        from django.core.cache import cache
        cache.clear()
        settings.STAPEL_AGENT = {"ANTHROPIC_API_KEY": "sk-ant-test"}
        captured = self._alias_sdk(monkeypatch, RuntimeError("rate_limit_error"))
        AnthropicProvider().complete(prompt="p", model="opus")
        assert captured["create_kwargs"]["model"] == "claude-opus-5-5"
        AnthropicProvider().complete(prompt="p", model="opus")
        assert captured["models"].calls == 1

    def test_missing_package_is_clear_error(self, settings, monkeypatch):
        settings.STAPEL_AGENT = {"ANTHROPIC_API_KEY": "sk-ant-test"}
        monkeypatch.setitem(sys.modules, "anthropic", None)
        with pytest.raises(ProviderError, match="not installed"):
            AnthropicProvider().complete(prompt="p", model="m")

    def _fake_sdk(self, monkeypatch, *, create=None):
        captured = {}
        fake = types.ModuleType("anthropic")

        class FakeMessages:
            def create(self, **kwargs):
                captured["create_kwargs"] = kwargs
                if create is not None:
                    return create(**kwargs)
                usage = types.SimpleNamespace(
                    input_tokens=9,
                    output_tokens=4,
                    cache_read_input_tokens=2,
                    cache_creation_input_tokens=1,
                )
                block = types.SimpleNamespace(type="text", text='{"done": 1}')
                return types.SimpleNamespace(content=[block], usage=usage)

        class FakeAnthropic:
            def __init__(self, **kwargs):
                captured["ctor"] = kwargs
                captured["api_key"] = kwargs.get("api_key")
                self.messages = FakeMessages()

        fake.Anthropic = FakeAnthropic
        monkeypatch.setitem(sys.modules, "anthropic", fake)
        return captured

    def test_success_and_usage_mapping(self, settings, monkeypatch):
        settings.STAPEL_AGENT = {"ANTHROPIC_API_KEY": "sk-ant-test"}
        captured = self._fake_sdk(monkeypatch)
        result = AnthropicProvider().complete(
            prompt="p", model="claude-sonnet-5", system_prompt="sys"
        )
        assert result.text == '{"done": 1}'
        assert result.input_tokens == 9
        assert result.output_tokens == 4
        assert result.cache_read_tokens == 2
        assert result.cache_write_tokens == 1
        assert captured["api_key"] == "sk-ant-test"
        kwargs = captured["create_kwargs"]
        assert kwargs["model"] == "claude-sonnet-5"
        assert kwargs["system"] == "sys"
        assert kwargs["max_tokens"] == 4096
        assert kwargs["messages"] == [{"role": "user", "content": "p"}]

    def test_no_system_kwarg_when_absent(self, settings, monkeypatch):
        settings.STAPEL_AGENT = {"ANTHROPIC_API_KEY": "sk-ant-test"}
        captured = self._fake_sdk(monkeypatch)
        AnthropicProvider().complete(prompt="p", model="m")
        assert "system" not in captured["create_kwargs"]

    def test_sdk_error_becomes_provider_error(self, settings, monkeypatch):
        settings.STAPEL_AGENT = {"ANTHROPIC_API_KEY": "sk-ant-test"}

        def boom(**kwargs):
            raise RuntimeError("rate limited")

        self._fake_sdk(monkeypatch, create=boom)
        with pytest.raises(ProviderError, match="rate limited"):
            AnthropicProvider().complete(prompt="p", model="m")

    def test_thinking_disabled_goes_on_the_wire(self, settings, monkeypatch):
        """0.43.0: `thinking="disabled"` becomes `thinking: {"type":
        "disabled"}` on the create kwargs — the SDK default is adaptive on
        newer Claude families, so a caller that priced quality without
        thinking must explicitly turn it off and the request has to say so."""
        settings.STAPEL_AGENT = {"ANTHROPIC_API_KEY": "sk-ant-test"}
        captured = self._fake_sdk(monkeypatch)
        AnthropicProvider().complete(
            prompt="p", model="claude-sonnet-5", thinking="disabled"
        )
        assert captured["create_kwargs"]["thinking"] == {"type": "disabled"}

    def test_thinking_adaptive_goes_on_the_wire(self, settings, monkeypatch):
        settings.STAPEL_AGENT = {"ANTHROPIC_API_KEY": "sk-ant-test"}
        captured = self._fake_sdk(monkeypatch)
        AnthropicProvider().complete(
            prompt="p", model="claude-sonnet-5", thinking="adaptive"
        )
        assert captured["create_kwargs"]["thinking"] == {"type": "adaptive"}

    def test_thinking_omitted_means_no_wire_field(self, settings, monkeypatch):
        """0.43.0: a caller that did not pass ``thinking`` leaves the field
        OFF the request entirely — no hidden default, so a pre-0.43.0 caller
        sees the request bytes the SDK would have sent."""
        settings.STAPEL_AGENT = {"ANTHROPIC_API_KEY": "sk-ant-test"}
        captured = self._fake_sdk(monkeypatch)
        AnthropicProvider().complete(prompt="p", model="claude-sonnet-5")
        assert "thinking" not in captured["create_kwargs"]

    def test_thinking_unknown_value_is_provider_error(self, settings, monkeypatch):
        settings.STAPEL_AGENT = {"ANTHROPIC_API_KEY": "sk-ant-test"}
        self._fake_sdk(monkeypatch)
        with pytest.raises(ProviderError, match="'disabled'"):
            AnthropicProvider().complete(
                prompt="p", model="claude-sonnet-5", thinking="off"
            )

    def test_stop_reason_is_carried_from_the_message(self, settings, monkeypatch):
        """0.43.0: the vendor's stop_reason is read off the message and
        placed on ProviderResult so a caller can tell a cut answer
        (``max_tokens``) from a clean one (``end_turn``) without re-parsing
        the body."""
        settings.STAPEL_AGENT = {"ANTHROPIC_API_KEY": "sk-ant-test"}

        def create_cut(**kwargs):
            usage = types.SimpleNamespace(
                input_tokens=10,
                output_tokens=4096,
                cache_read_input_tokens=0,
                cache_creation_input_tokens=0,
            )
            block = types.SimpleNamespace(type="text", text='{"done')
            return types.SimpleNamespace(
                content=[block], usage=usage, stop_reason="max_tokens"
            )

        self._fake_sdk(monkeypatch, create=create_cut)
        result = AnthropicProvider().complete(prompt="p", model="m")
        assert result.stop_reason == "max_tokens"

    def test_stop_reason_default_when_message_has_none(self, settings, monkeypatch):
        settings.STAPEL_AGENT = {"ANTHROPIC_API_KEY": "sk-ant-test"}
        self._fake_sdk(monkeypatch)  # default fake has no stop_reason attribute
        result = AnthropicProvider().complete(prompt="p", model="m")
        assert result.stop_reason is None


#: Synthetic stand-ins for the check pass's two blocks.
_CACHED_BLOCKS = [
    {"type": "text", "text": "SHARED TRANSCRIPT", "cache_control": {"type": "ephemeral"}},
    {"type": "text", "text": "QUESTION 1"},
]


class TestAnthropicContentBlocks:
    """0.44.0: ``user_content_blocks`` is the content array on the wire."""

    #: The same SDK fake TestAnthropic uses (one definition, not a copy).
    _fake_sdk = TestAnthropic._fake_sdk

    @pytest.fixture(autouse=True)
    def _clean_env(self, monkeypatch):
        for name in ("ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_BASE_URL"):
            monkeypatch.delenv(name, raising=False)

    def test_blocks_go_on_the_wire_as_a_list_with_cache_control(
        self, settings, monkeypatch
    ):
        settings.STAPEL_AGENT = {"ANTHROPIC_API_KEY": "sk-ant-test"}
        captured = self._fake_sdk(monkeypatch)
        AnthropicProvider().complete(
            prompt="", model="claude-sonnet-5", system_prompt="sys",
            user_content_blocks=_CACHED_BLOCKS, schema={"type": "object"},
            thinking="disabled",
        )
        kwargs = captured["create_kwargs"]
        content = kwargs["messages"][0]["content"]
        assert kwargs["messages"][0]["role"] == "user"
        assert isinstance(content, list)
        assert content == _CACHED_BLOCKS
        assert content[0]["cache_control"] == {"type": "ephemeral"}
        assert "cache_control" not in content[1]
        # Everything else on the request is what it always was.
        assert kwargs["system"] == "sys"
        assert kwargs["thinking"] == {"type": "disabled"}
        assert "output_config" in kwargs

    def test_the_wire_blocks_are_copies(self, settings, monkeypatch):
        settings.STAPEL_AGENT = {"ANTHROPIC_API_KEY": "sk-ant-test"}
        captured = self._fake_sdk(monkeypatch)
        mine = [dict(b) for b in _CACHED_BLOCKS]
        AnthropicProvider().complete(prompt="", model="m", user_content_blocks=mine)
        sent = captured["create_kwargs"]["messages"][0]["content"]
        assert sent[0] is not mine[0]
        assert sent[0]["cache_control"] is not mine[0]["cache_control"]

    def test_a_ttl_passes_through(self, settings, monkeypatch):
        settings.STAPEL_AGENT = {"ANTHROPIC_API_KEY": "sk-ant-test"}
        captured = self._fake_sdk(monkeypatch)
        blocks = [{"type": "text", "text": "T",
                   "cache_control": {"type": "ephemeral", "ttl": "1h"}}]
        AnthropicProvider().complete(prompt="", model="m", user_content_blocks=blocks)
        sent = captured["create_kwargs"]["messages"][0]["content"]
        assert sent == blocks

    def test_cache_usage_is_reported(self, settings, monkeypatch):
        settings.STAPEL_AGENT = {"ANTHROPIC_API_KEY": "sk-ant-test"}

        def cached(**kwargs):
            usage = types.SimpleNamespace(
                input_tokens=12, output_tokens=3,
                cache_read_input_tokens=0, cache_creation_input_tokens=4096,
            )
            block = types.SimpleNamespace(type="text", text='{"a": 1}')
            return types.SimpleNamespace(content=[block], usage=usage,
                                         stop_reason="end_turn")

        self._fake_sdk(monkeypatch, create=cached)
        result = AnthropicProvider().complete(
            prompt="", model="m", user_content_blocks=_CACHED_BLOCKS,
        )
        assert result.input_tokens == 12
        assert result.cache_write_tokens == 4096
        assert result.cache_read_tokens == 0

    def test_blocks_and_images_are_mutually_exclusive(self, settings, monkeypatch):
        from stapel_agent.images.base import ImageRef

        settings.STAPEL_AGENT = {"ANTHROPIC_API_KEY": "sk-ant-test"}
        captured = self._fake_sdk(monkeypatch)
        with pytest.raises(ProviderError, match="mutually exclusive") as info:
            AnthropicProvider().complete(
                prompt="", model="m", user_content_blocks=_CACHED_BLOCKS,
                images=[ImageRef(url="https://x/y.png")],
            )
        assert info.value.reason == "input"
        assert "create_kwargs" not in captured

    def test_blocks_and_a_prompt_are_mutually_exclusive(self, settings, monkeypatch):
        settings.STAPEL_AGENT = {"ANTHROPIC_API_KEY": "sk-ant-test"}
        captured = self._fake_sdk(monkeypatch)
        with pytest.raises(ProviderError, match="mutually exclusive") as info:
            AnthropicProvider().complete(
                prompt="p", model="m", user_content_blocks=_CACHED_BLOCKS,
            )
        assert info.value.reason == "input"
        assert "create_kwargs" not in captured

    @pytest.mark.parametrize(
        "block",
        [
            {"type": "image", "source": {}},
            {"type": "text"},
            {"type": "text", "text": 7},
            {"type": "text", "text": "x", "citations": True},
            {"type": "text", "text": "x", "cache_control": {"type": "persistent"}},
            {"type": "text", "text": "x", "cache_control": {"type": "ephemeral", "ttl": "10m"}},
            {"type": "text", "text": "x", "cache_control": {"type": "ephemeral", "scope": "x"}},
            {"type": "text", "text": "x", "cache_control": "ephemeral"},
            "plain string",
        ],
    )
    def test_a_malformed_block_is_refused_before_the_call(
        self, settings, monkeypatch, block
    ):
        settings.STAPEL_AGENT = {"ANTHROPIC_API_KEY": "sk-ant-test"}
        captured = self._fake_sdk(monkeypatch)
        with pytest.raises(ProviderError) as info:
            AnthropicProvider().complete(
                prompt="", model="m", user_content_blocks=[block],
            )
        assert info.value.reason == "input"
        assert "create_kwargs" not in captured

    def test_the_refusal_never_quotes_the_text(self, settings, monkeypatch):
        settings.STAPEL_AGENT = {"ANTHROPIC_API_KEY": "sk-ant-test"}
        self._fake_sdk(monkeypatch)
        with pytest.raises(ProviderError) as info:
            AnthropicProvider().complete(
                prompt="", model="m",
                user_content_blocks=[{"type": "text", "text": "SECRET-MEETING-TEXT",
                                      "cache_control": {"type": "bogus"}}],
            )
        assert "SECRET-MEETING-TEXT" not in str(info.value)

    def test_a_shape_refusal_needs_no_credential(self, settings, monkeypatch):
        monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
        settings.STAPEL_AGENT = {"ANTHROPIC_API_KEY": "", "ANTHROPIC_AUTH_TOKEN": ""}
        with pytest.raises(ProviderError) as info:
            AnthropicProvider().complete(
                prompt="", model="m", user_content_blocks=[{"type": "image"}],
            )
        assert info.value.reason == "input"

    def test_no_blocks_keeps_the_string_content(self, settings, monkeypatch):
        settings.STAPEL_AGENT = {"ANTHROPIC_API_KEY": "sk-ant-test"}
        captured = self._fake_sdk(monkeypatch)
        AnthropicProvider().complete(prompt="p", model="m", user_content_blocks=None)
        assert captured["create_kwargs"]["messages"] == [{"role": "user", "content": "p"}]


class TestOtherProvidersRefuseContentBlocks:
    """0.44.0: the service never routes blocks to these (their
    supports_content_blocks is False); a direct call is refused plainly."""

    def test_capability_flags(self):
        assert LlmProvider.supports_content_blocks is False
        assert AnthropicProvider.supports_content_blocks is True
        assert OpenAICompatProvider.supports_content_blocks is False
        assert ClaudeCodeCLIProvider.supports_content_blocks is False

    def test_openai_compat_refuses_blocks(self, settings, monkeypatch):
        settings.STAPEL_AGENT = {"OPENAI_COMPAT_BASE_URL": "https://api.example.test/v1"}

        def no_network(*args, **kwargs):  # pragma: no cover - must not run
            raise AssertionError("no request may be sent")

        monkeypatch.setattr("requests.post", no_network)
        with pytest.raises(ProviderError, match="only supported by the anthropic") as info:
            OpenAICompatProvider().complete(
                prompt="", model="gpt-x", user_content_blocks=_CACHED_BLOCKS,
            )
        assert info.value.reason == "input"

    def test_claude_cli_refuses_blocks(self, monkeypatch):
        def no_cli(*args, **kwargs):  # pragma: no cover - must not run
            raise AssertionError("the CLI may not be spawned")

        monkeypatch.setattr(subprocess, "run", no_cli)
        with pytest.raises(ProviderError, match="only supported by the anthropic") as info:
            ClaudeCodeCLIProvider().complete(
                prompt="", model="sonnet", user_content_blocks=_CACHED_BLOCKS,
            )
        assert info.value.reason == "input"


class TestProviderBaseThinking:
    """0.43.0: supports_thinking is the capability flag; the services layer
    uses it, not an isinstance / hasattr guess, to decide whether to forward
    the kwarg (tests in test_services.py cover the forwarding itself)."""

    def test_default_supports_thinking_is_false(self):
        assert LlmProvider.supports_thinking is False

    def test_anthropic_supports_thinking_true(self):
        assert AnthropicProvider.supports_thinking is True

    def test_provider_result_stop_reason_default(self):
        assert ProviderResult(text="x").stop_reason is None


class TestOpenAICompatProxyAndTokenParam:
    """0.13.2: OPENAI_COMPAT_PROXY / OPENAI_COMPAT_MAX_TOKENS_PARAM."""

    def _capture_post(self, monkeypatch):
        captured = {}

        class FakeResponse:
            status_code = 200
            text = "{}"

            def json(self):
                return {"choices": [{"message": {"content": "ok"}}], "usage": {}}

        def fake_post(url, json=None, headers=None, timeout=None, proxies=None):
            captured.update(url=url, json=json, proxies=proxies)
            return FakeResponse()

        monkeypatch.setattr(
            "stapel_agent.providers.openai_compat.requests.post", fake_post
        )
        return captured

    def test_default_is_max_tokens_and_no_proxy(self, settings, monkeypatch):
        settings.STAPEL_AGENT = {"OPENAI_COMPAT_BASE_URL": "https://x.test/v1"}
        captured = self._capture_post(monkeypatch)
        OpenAICompatProvider().complete(prompt="p", model="m", max_tokens=7)
        assert captured["json"]["max_tokens"] == 7
        assert "max_completion_tokens" not in captured["json"]
        assert captured["proxies"] is None

    def test_proxy_and_max_completion_tokens_go_out(self, settings, monkeypatch):
        settings.STAPEL_AGENT = {
            "OPENAI_COMPAT_BASE_URL": "https://x.test/v1",
            "OPENAI_COMPAT_PROXY": "socks5h://proxy.test:2000",
            "OPENAI_COMPAT_MAX_TOKENS_PARAM": "max_completion_tokens",
        }
        captured = self._capture_post(monkeypatch)
        OpenAICompatProvider().complete(prompt="p", model="m", max_tokens=7)
        assert captured["json"]["max_completion_tokens"] == 7
        assert "max_tokens" not in captured["json"]
        assert captured["proxies"] == {
            "http": "socks5h://proxy.test:2000",
            "https": "socks5h://proxy.test:2000",
        }

    def test_bad_token_param_is_a_configuration_error(self, settings):
        settings.STAPEL_AGENT = {
            "OPENAI_COMPAT_BASE_URL": "https://x.test/v1",
            "OPENAI_COMPAT_MAX_TOKENS_PARAM": "max_output_tokens",
        }
        err = OpenAICompatProvider.configuration_error()
        assert err and "OPENAI_COMPAT_MAX_TOKENS_PARAM" in err

    def test_socks_without_pysocks_is_a_configuration_error(self, settings, monkeypatch):
        import builtins

        real_import = builtins.__import__

        def no_socks(name, *a, **kw):
            if name == "socks":
                raise ImportError("no PySocks")
            return real_import(name, *a, **kw)

        monkeypatch.setattr(builtins, "__import__", no_socks)
        settings.STAPEL_AGENT = {
            "OPENAI_COMPAT_BASE_URL": "https://x.test/v1",
            "OPENAI_COMPAT_PROXY": "socks5h://proxy.test:2000",
        }
        err = OpenAICompatProvider.configuration_error()
        assert err and "stapel-agent[socks]" in err

    def test_http_proxy_needs_no_extra(self, settings):
        settings.STAPEL_AGENT = {
            "OPENAI_COMPAT_BASE_URL": "https://x.test/v1",
            "OPENAI_COMPAT_PROXY": "http://proxy.test:3128",
        }
        assert OpenAICompatProvider.configuration_error() is None


class TestASecondEndpointOfTheSameDialect:
    """A deployment needs somewhere for the fallback chain to GO.

    The primary reads ``OPENAI_COMPAT_*``. A second vendor's endpoint is
    a second registration naming its own settings — not a fork of this
    adapter, and not settings juggled around a call.
    """

    def test_a_subclass_reads_the_settings_it_declares(self, settings):
        from stapel_agent.providers.openai_compat import OpenAICompatProvider

        class Secondary(OpenAICompatProvider):
            name = "openai-compat-secondary"
            base_url_setting = "SECOND_BASE_URL"
            api_key_setting = "SECOND_API_KEY"
            models_setting = "SECOND_MODELS"

        settings.STAPEL_AGENT = {
            **getattr(settings, "STAPEL_AGENT", {}),
            "OPENAI_COMPAT_BASE_URL": "https://primary.test/v1",
            "SECOND_BASE_URL": "https://secondary.test/v1",
            "SECOND_API_KEY": "k",
            "SECOND_MODELS": {"medium": "their-model-name"},
        }

        assert Secondary.configuration_error() is None
        assert Secondary().resolve_model("medium", "ours") == "their-model-name"

    def test_its_configuration_error_names_ITS_setting(self, settings):
        from stapel_agent.providers.openai_compat import OpenAICompatProvider

        class Secondary(OpenAICompatProvider):
            name = "openai-compat-secondary"
            base_url_setting = "SECOND_BASE_URL"

        settings.STAPEL_AGENT = {
            **getattr(settings, "STAPEL_AGENT", {}),
            "OPENAI_COMPAT_BASE_URL": "https://primary.test/v1",
            "SECOND_BASE_URL": "",
        }

        # Naming the primary's key here would send an operator to fix a
        # setting that is already correct.
        assert "SECOND_BASE_URL" in Secondary.configuration_error()
