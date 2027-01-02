"""0.45.0 R4: ``model`` may also be an exact Claude id from the model table.
Sizes keep working unchanged. An exact id can never slip past the size
ceiling: one that maps to no configured size is treated as the largest
(fail closed). The ledger's ``model_size`` column is 16 characters, so an
exact id is recorded as "exact" there, and the id goes in ``model``."""
import pytest

from stapel_agent import services
from stapel_agent.models import PromptLog, PromptSource


@pytest.mark.django_db
class TestExactModelIds:
    def test_an_exact_id_is_served_and_the_served_model_is_recorded(self, fake_provider):
        out = services.complete("p", "claude-sonnet-5-6", source=PromptSource.OTHER)
        assert out["status"] == "ok"
        assert fake_provider.calls[-1]["model"] == "claude-sonnet-5-6"
        row = PromptLog.objects.order_by("-id").first()
        assert row.model == "claude-sonnet-5-6"
        assert len(row.model_size) <= 16

    def test_an_id_outside_the_table_is_refused_without_a_call(self, fake_provider):
        out = services.complete("p", "claude-opus-9", source=PromptSource.OTHER)
        assert out["status"] == "failure"
        assert fake_provider.calls == []

    def test_sizes_keep_working_and_map_to_the_configured_models(self, fake_provider):
        out = services.complete("p", "small", source=PromptSource.OTHER)
        assert out["status"] == "ok"
        assert fake_provider.calls[-1]["model"] == "claude-haiku-4-5-20251001"

    def test_complete_json_accepts_an_exact_id(self, fake_provider):
        out = services.complete_json("p", "claude-opus-5-6")
        assert out["status"] == "ok"
        assert fake_provider.calls[-1]["model"] == "claude-opus-5-6"

    def test_an_exact_id_falls_under_the_size_ceiling(self, fake_provider, monkeypatch):
        from stapel_agent.services import REASON_MODEL_SIZE_CEILING

        monkeypatch.setattr(
            services, "resolve_size_ceiling", lambda user_id, workspace_id=None: "small"
        )
        # The default config maps "claude-sonnet-5" to the medium size.
        above = services.complete("p", "claude-sonnet-5", source=PromptSource.OTHER, user_id="u-1")
        assert above["status"] == "failure"
        assert above["reason"] == REASON_MODEL_SIZE_CEILING
        # Not mapped to any configured size: fail closed, as the largest.
        unmapped = services.complete("p", "claude-opus-5-6", source=PromptSource.OTHER, user_id="u-1")
        assert unmapped["reason"] == REASON_MODEL_SIZE_CEILING
        assert fake_provider.calls == []
