"""0.46.0 - ``STT_EXPLICIT_FALLBACKS``: a host may give an EXPLICITLY pinned STT
provider a fallback chain.

Pinned here: the chain a listed pin gets; that every other input keeps the
0.45.0 answer (an unset or empty setting included, byte for byte); the walk and
the record it leaves; the checks; the catalogue echo; and that the setting
cannot come from the environment."""
import json

import pytest

from stapel_agent import services
from stapel_agent.checks import check_stt_providers
from stapel_agent.conf import NO_ENV, agent_settings
from stapel_agent.models import PromptLog, PromptStatus
from stapel_agent.stt.base import AudioRef
from stapel_agent.stt.router import select_chain
from stapel_agent.tests.fakes import (
    FakeSttProvider,
    RetryableSttProvider,
    SecondSttProvider,
)

AUDIO = AudioRef(url="https://minio.test/bucket/rec.mp3?X-Sig=s3cr3t")
WHAT_CHAIN = ["gigaam", "elevenlabs", "assemblyai_u3pro"]


class TestExplicitPinChain:
    def test_a_listed_pin_gets_its_fallbacks_in_order(self, settings):
        settings.STAPEL_AGENT = {
            "STT_EXPLICIT_FALLBACKS": {"gigaam": ["elevenlabs", "assemblyai_u3pro"]}
        }
        assert select_chain("ru", provider="gigaam") == WHAT_CHAIN

    def test_an_unlisted_pin_keeps_its_single_name(self, settings):
        settings.STAPEL_AGENT = {
            "STT_EXPLICIT_FALLBACKS": {"gigaam": ["elevenlabs", "assemblyai_u3pro"]}
        }
        assert select_chain("ru", provider="elevenlabs") == ["elevenlabs"]
        assert select_chain("ru", provider="assemblyai_u3pro") == ["assemblyai_u3pro"]

    def test_the_fallbacks_are_deduplicated_and_falsy_names_dropped(self, settings):
        settings.STAPEL_AGENT = {
            "STT_EXPLICIT_FALLBACKS": {"a": ["b", "a", "", None, "b", "c"]}
        }
        assert select_chain(None, provider="a") == ["a", "b", "c"]

    def test_a_listed_pin_ignores_routes_the_default_and_the_chain(self, settings):
        settings.STAPEL_AGENT = {
            "DEFAULT_STT_PROVIDER": "a",
            "STT_FALLBACK_CHAIN": ["b"],
            "STT_LANGUAGE_ROUTES": {"ru": ["whisper-http"]},
            "STT_EXPLICIT_FALLBACKS": {"gigaam": ["elevenlabs"]},
        }
        assert select_chain("ru", provider="gigaam") == ["gigaam", "elevenlabs"]

    def test_routed_calls_never_see_the_explicit_fallbacks(self, settings):
        settings.STAPEL_AGENT = {
            "DEFAULT_STT_PROVIDER": "a",
            "STT_FALLBACK_CHAIN": ["b"],
            "STT_LANGUAGE_ROUTES": {"ru": ["whisper-http"]},
            "STT_EXPLICIT_FALLBACKS": {"gigaam": ["elevenlabs"]},
        }
        assert select_chain("ru") == ["whisper-http"]
        assert select_chain("en") == ["a", "b"]
        assert select_chain(None) == ["a", "b"]


@pytest.mark.parametrize(
    "overlay",
    [{}, {"STT_EXPLICIT_FALLBACKS": {}}, {"STT_EXPLICIT_FALLBACKS": None}],
    ids=["absent", "empty", "none"],
)
class TestUnsetSettingIsTheAnswerOf0450:
    def test_every_input_answers_as_before(self, settings, overlay):
        settings.STAPEL_AGENT = {
            "DEFAULT_STT_PROVIDER": "a",
            "STT_FALLBACK_CHAIN": ["b", "c"],
            "STT_LANGUAGE_ROUTES": {"ru": ["gigaam", "whisper-http"]},
            **overlay,
        }
        assert select_chain(None) == ["a", "b", "c"]
        assert select_chain("ru") == ["gigaam", "whisper-http"]
        assert select_chain("en") == ["a", "b", "c"]
        assert select_chain("ru", provider="gigaam") == ["gigaam"]
        assert select_chain("ru", provider="elevenlabs") == ["elevenlabs"]
        assert select_chain("ru", provider="") == ["gigaam", "whisper-http"]


@pytest.mark.django_db
class TestPinnedTranscribeWalksItsFallbacks:
    def test_a_retryable_failure_of_the_pin_falls_to_its_fallback(
        self, settings, fake_stt
    ):
        settings.STAPEL_AGENT = {
            **settings.STAPEL_AGENT,
            "STT_EXPLICIT_FALLBACKS": {"retry-stt": ["fake-stt"]},
        }
        result = services.transcribe(AUDIO, provider="retry-stt")
        assert result["status"] == "ok"
        assert result["provider_used"] == "fake-stt"
        assert result["fallback_used"] is True
        assert len(RetryableSttProvider.calls) == 1
        assert len(FakeSttProvider.calls) == 1

    def test_the_ledger_row_and_the_reply_record_each_try(self, settings, fake_stt):
        settings.STAPEL_AGENT = {
            **settings.STAPEL_AGENT,
            "STT_EXPLICIT_FALLBACKS": {"retry-stt": ["fake-stt"]},
        }
        result = services.transcribe(AUDIO, provider="retry-stt")
        log = PromptLog.objects.get()
        assert log.status == PromptStatus.SUCCESS
        assert log.model == "fake-stt"
        assert log.metadata["fallback_used"] is True
        assert [a["provider"] for a in log.metadata["attempts"]] == [
            "retry-stt",
            "fake-stt",
        ]
        assert [a["error_kind"] for a in log.metadata["attempts"]] == [
            "retryable",
            None,
        ]
        # The success reply names the provider that answered and the fallback;
        # the per-try record lives in the ledger row, as before 0.46.0.
        assert result["provider_used"] == "fake-stt"
        assert result["fallback_used"] is True
        assert "provider_attempts" not in result

    def test_a_fatal_failure_of_the_pin_does_not_fall_back(self, settings, fake_stt):
        settings.STAPEL_AGENT = {
            **settings.STAPEL_AGENT,
            "STT_EXPLICIT_FALLBACKS": {"fatal-stt": ["fake-stt"]},
        }
        result = services.transcribe(AUDIO, provider="fatal-stt")
        assert result == {"status": "failure", "reason": "audio is not decodable"}
        assert FakeSttProvider.calls == []

    def test_when_every_listed_provider_fails_the_reason_names_each(
        self, settings, fake_stt
    ):
        # "ghost" is unregistered: it records an attempt and the walk ends. A
        # quota-stt fallback would raise a provider alert, and that alert is
        # throttled per process, so it would silence the alert test that runs
        # after this module.
        settings.STAPEL_AGENT = {
            **settings.STAPEL_AGENT,
            "STT_EXPLICIT_FALLBACKS": {"retry-stt": ["ghost"]},
        }
        result = services.transcribe(AUDIO, provider="retry-stt")
        assert result["status"] == "failure"
        assert result["reason"].startswith(
            "all STT providers failed: retry-stt (unavailable): stt rate limited; ghost ("
        )
        assert [a["provider"] for a in result["provider_attempts"]] == [
            "retry-stt",
            "ghost",
        ]

    def test_a_pin_not_listed_still_never_falls_back(self, settings, fake_stt):
        settings.STAPEL_AGENT = {
            **settings.STAPEL_AGENT,
            "STT_EXPLICIT_FALLBACKS": {"fake-stt": ["fake-stt-2"]},
            "STT_FALLBACK_CHAIN": ["fake-stt"],
        }
        result = services.transcribe(AUDIO, provider="retry-stt")
        assert result["status"] == "failure"
        assert FakeSttProvider.calls == []
        assert SecondSttProvider.calls == []

    def test_a_listed_pin_that_answers_uses_no_fallback(self, settings, fake_stt):
        settings.STAPEL_AGENT = {
            **settings.STAPEL_AGENT,
            "STT_EXPLICIT_FALLBACKS": {"fake-stt": ["fake-stt-2"]},
        }
        result = services.transcribe(AUDIO, provider="fake-stt")
        assert result["status"] == "ok"
        assert result["provider_used"] == "fake-stt"
        assert result["fallback_used"] is False
        assert SecondSttProvider.calls == []


@pytest.mark.django_db
class TestTheReplyIsByteIdenticalWhenUnset:
    @staticmethod
    def _answer(settings, overlay, provider):
        settings.STAPEL_AGENT = {**settings.STAPEL_AGENT, **overlay}
        result = services.transcribe(AUDIO, language="en", provider=provider)
        return json.dumps(result, sort_keys=True, default=str)

    @pytest.mark.parametrize("provider", ["fake-stt", "retry-stt", None])
    def test_absent_empty_and_unlisted_answer_the_same_bytes(
        self, settings, fake_stt, provider
    ):
        absent = self._answer(settings, {}, provider)
        empty = self._answer(settings, {"STT_EXPLICIT_FALLBACKS": {}}, provider)
        unlisted = self._answer(
            settings, {"STT_EXPLICIT_FALLBACKS": {"fatal-stt": ["fake-stt-2"]}}, provider
        )
        assert absent == empty == unlisted


class TestCatalogueEcho:
    def test_the_key_is_absent_when_unset(self, settings):
        assert "explicit_fallbacks" not in services.stt_catalog()
        settings.STAPEL_AGENT = {"STT_EXPLICIT_FALLBACKS": {}}
        assert "explicit_fallbacks" not in services.stt_catalog()

    def test_the_pins_are_echoed_when_set(self, settings):
        settings.STAPEL_AGENT = {"STT_EXPLICIT_FALLBACKS": {"elevenlabs": ["assemblyai"]}}
        catalog = services.stt_catalog()
        assert catalog["explicit_fallbacks"] == {"elevenlabs": ["assemblyai"]}
        assert catalog["status"] == "ok"


class TestChecks:
    @staticmethod
    def _explicit(issues):
        return [i for i in issues if "STT_EXPLICIT_FALLBACKS" in i.msg]

    def test_a_valid_setting_raises_no_issue(self, settings):
        settings.STAPEL_AGENT = {"STT_EXPLICIT_FALLBACKS": {"elevenlabs": ["assemblyai"]}}
        assert self._explicit(check_stt_providers(None)) == []

    def test_an_unknown_key_and_an_unknown_value_are_w004(self, settings):
        settings.STAPEL_AGENT = {"STT_EXPLICIT_FALLBACKS": {"gigam": ["ghost"]}}
        issues = self._explicit(check_stt_providers(None))
        assert [i.id for i in issues] == ["stapel_agent.W004", "stapel_agent.W004"]
        assert "'gigam'" in issues[0].msg
        assert "'ghost'" in issues[1].msg

    def test_a_string_value_is_refused_not_walked(self, settings):
        settings.STAPEL_AGENT = {"STT_EXPLICIT_FALLBACKS": {"elevenlabs": "assemblyai"}}
        issues = self._explicit(check_stt_providers(None))
        assert [i.id for i in issues] == ["stapel_agent.W004"]
        assert "must be a list" in issues[0].msg
        assert "'elevenlabs'" in issues[0].msg

    def test_a_setting_that_is_not_a_dict_is_w004(self, settings):
        settings.STAPEL_AGENT = {"STT_EXPLICIT_FALLBACKS": ["elevenlabs"]}
        issues = self._explicit(check_stt_providers(None))
        assert [i.id for i in issues] == ["stapel_agent.W004"]
        assert "must be a dict" in issues[0].msg


class TestTheEnvironmentCannotSetIt:
    def test_the_key_is_in_no_env(self):
        assert "STT_EXPLICIT_FALLBACKS" in NO_ENV

    def test_an_environment_variable_is_ignored(self, monkeypatch):
        monkeypatch.setenv("STT_EXPLICIT_FALLBACKS", '{"gigaam": ["elevenlabs"]}')
        agent_settings.reload()
        try:
            assert agent_settings.STT_EXPLICIT_FALLBACKS == {}
        finally:
            monkeypatch.undo()
            agent_settings.reload()


class TestAMisconfiguredSettingDegrades:
    """A bad STT_EXPLICIT_FALLBACKS must not crash a call. The bad part falls
    back to the 0.45.0 answer, and checks.py names it at startup (W004)."""

    @pytest.mark.parametrize(
        "setting",
        [["elevenlabs"], "elevenlabs", ("elevenlabs",), 5],
        ids=["list", "text", "tuple", "number"],
    )
    def test_a_setting_that_is_not_a_dict_leaves_every_pin_single_name(
        self, settings, setting
    ):
        settings.STAPEL_AGENT = {"STT_EXPLICIT_FALLBACKS": setting}
        assert select_chain("ru", provider="gigaam") == ["gigaam"]
        assert select_chain("ru", provider="elevenlabs") == ["elevenlabs"]
        assert select_chain("ru") == ["whisper-http"]

    def test_the_catalogue_answers_as_if_unset_for_a_non_dict_setting(self, settings):
        settings.STAPEL_AGENT = {"STT_EXPLICIT_FALLBACKS": ["elevenlabs"]}
        catalog = services.stt_catalog()
        assert catalog["status"] == "ok"
        assert "explicit_fallbacks" not in catalog

    @pytest.mark.django_db
    def test_a_pinned_call_with_a_non_dict_setting_answers_as_0_45_0(
        self, settings, fake_stt
    ):
        settings.STAPEL_AGENT = {
            **settings.STAPEL_AGENT,
            "STT_EXPLICIT_FALLBACKS": ["fake-stt"],
        }
        result = services.transcribe(AUDIO, provider="retry-stt")
        assert result["status"] == "failure"
        assert result["reason"] == (
            "all STT providers failed: retry-stt (unavailable): stt rate limited"
        )
        assert FakeSttProvider.calls == []

    def test_a_string_value_gives_its_key_no_fallbacks(self, settings):
        settings.STAPEL_AGENT = {"STT_EXPLICIT_FALLBACKS": {"gigaam": "elevenlabs"}}
        assert select_chain("ru", provider="gigaam") == ["gigaam"]

    @pytest.mark.django_db
    def test_a_string_value_is_not_walked_letter_by_letter(self, settings, fake_stt):
        settings.STAPEL_AGENT = {
            **settings.STAPEL_AGENT,
            "STT_EXPLICIT_FALLBACKS": {"retry-stt": "fake-stt"},
        }
        result = services.transcribe(AUDIO, provider="retry-stt")
        assert result["reason"] == (
            "all STT providers failed: retry-stt (unavailable): stt rate limited"
        )
        assert FakeSttProvider.calls == []

    def test_the_catalogue_keeps_the_good_part_and_drops_the_bad(self, settings):
        settings.STAPEL_AGENT = {
            "STT_EXPLICIT_FALLBACKS": {
                "gigaam": "elevenlabs",
                "elevenlabs": ["assemblyai"],
            }
        }
        assert services.stt_catalog()["explicit_fallbacks"] == {
            "elevenlabs": ["assemblyai"]
        }
        assert select_chain("ru", provider="gigaam") == ["gigaam"]
        assert select_chain(None, provider="elevenlabs") == [
            "elevenlabs",
            "assemblyai",
        ]

    def test_the_catalogue_echoes_exactly_what_the_router_walks(self, settings):
        from stapel_agent.stt.router import explicit_fallbacks

        settings.STAPEL_AGENT = {
            "STT_EXPLICIT_FALLBACKS": {
                "gigaam": "elevenlabs",
                "elevenlabs": ["assemblyai"],
                "whisper-http": [],
            }
        }
        assert explicit_fallbacks() == {"elevenlabs": ["assemblyai"]}
        assert services.stt_catalog()["explicit_fallbacks"] == explicit_fallbacks()

    def test_a_non_text_entry_is_dropped_not_a_crash(self, settings):
        settings.STAPEL_AGENT = {
            "STT_EXPLICIT_FALLBACKS": {
                "gigaam": [{"name": "elevenlabs"}, "elevenlabs", None]
            }
        }
        assert select_chain("ru", provider="gigaam") == ["gigaam", "elevenlabs"]
        assert services.stt_catalog()["explicit_fallbacks"] == {
            "gigaam": ["elevenlabs"]
        }

    def test_a_non_text_key_is_dropped(self, settings):
        settings.STAPEL_AGENT = {
            "STT_EXPLICIT_FALLBACKS": {5: ["elevenlabs"], "": ["assemblyai"]}
        }
        assert "explicit_fallbacks" not in services.stt_catalog()
        assert select_chain(None, provider="") == ["whisper-http"]

    def test_startup_names_a_non_text_entry_without_crashing(self, settings):
        settings.STAPEL_AGENT = {
            "STT_EXPLICIT_FALLBACKS": {"elevenlabs": [{"name": "assemblyai"}]}
        }
        issues = [
            i for i in check_stt_providers(None) if "STT_EXPLICIT_FALLBACKS" in i.msg
        ]
        assert [i.id for i in issues] == ["stapel_agent.W004"]
        assert "not a provider name" in issues[0].msg

    def test_a_none_value_is_no_fallbacks_and_no_warning(self, settings):
        # elevenlabs is a registered name in this environment; an unregistered
        # key would earn its own W004 and hide what this test is about.
        settings.STAPEL_AGENT = {"STT_EXPLICIT_FALLBACKS": {"elevenlabs": None}}
        assert select_chain("ru", provider="elevenlabs") == ["elevenlabs"]
        assert "explicit_fallbacks" not in services.stt_catalog()
        issues = [
            i for i in check_stt_providers(None) if "STT_EXPLICIT_FALLBACKS" in i.msg
        ]
        assert issues == []

    def test_startup_names_a_non_text_key(self, settings):
        settings.STAPEL_AGENT = {"STT_EXPLICIT_FALLBACKS": {5: ["elevenlabs"]}}
        issues = [
            i for i in check_stt_providers(None) if "STT_EXPLICIT_FALLBACKS" in i.msg
        ]
        assert [i.id for i in issues] == ["stapel_agent.W004"]
        assert "not a provider name" in issues[0].msg
