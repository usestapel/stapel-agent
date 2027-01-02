"""0.45.0 R7: ``stop_reason: "refusal"`` ends as its own failure reason. Before
0.45.0 it reached ``complete_json`` as an empty text, and the caller got
"Failed to parse JSON from LLM response"; ``complete`` reported it as a
success. The refusal is the request's own (content) refusal, so it is an
input failure and ends the provider chain."""
import pytest

from stapel_agent import services
from stapel_agent.models import PromptLog, PromptSource, PromptStatus
from stapel_agent.providers.base import ProviderResult


@pytest.mark.django_db
class TestRefusalIsItsOwnFailure:
    def _refuse(self, fake_provider):
        fake_provider.result = ProviderResult(
            text="", input_tokens=7, output_tokens=0, stop_reason="refusal"
        )

    def test_complete_json_reports_the_refusal_as_its_reason(self, fake_provider):
        self._refuse(fake_provider)
        out = services.complete_json("p", "medium")
        assert out["status"] == "failure"
        assert out["reason"] == "refusal"
        assert out["stop_reason"] == "refusal"

    def test_complete_does_not_report_a_refusal_as_a_success(self, fake_provider):
        self._refuse(fake_provider)
        out = services.complete("p", "medium", source=PromptSource.OTHER)
        assert out["status"] == "failure"
        assert out["reason"] == "refusal"
        assert out["failure_class"] == "input"

    def test_the_ledger_row_of_a_refusal_is_an_error_row(self, fake_provider):
        self._refuse(fake_provider)
        services.complete("p", "medium", source=PromptSource.OTHER)
        row = PromptLog.objects.order_by("-id").first()
        assert row is not None
        assert row.status == PromptStatus.ERROR
        assert row.input_tokens == 7

    def test_a_checkpointed_refusal_is_served_as_the_same_refusal(self, fake_provider):
        # The first call is paid and stored under its key; the retry is served
        # from the checkpoint with no provider call, and still refuses.
        self._refuse(fake_provider)
        first = services.complete(
            "p", "medium", source=PromptSource.OTHER,
            idempotency_key="job-refusal", skip_cache=True,
        )
        second = services.complete(
            "p", "medium", source=PromptSource.OTHER,
            idempotency_key="job-refusal", skip_cache=True,
        )
        assert first["reason"] == second["reason"] == "refusal"
        assert second["stop_reason"] == "refusal"
        assert len(fake_provider.calls) == 1
        assert PromptLog.objects.order_by("-id").first().status == PromptStatus.ERROR

    def test_a_normal_answer_is_unchanged(self, fake_provider):
        fake_provider.result = ProviderResult(text='{"answer": 1}', stop_reason="end_turn")
        out = services.complete_json("p", "medium")
        assert out["status"] == "ok"
        assert out["stop_reason"] == "end_turn"
