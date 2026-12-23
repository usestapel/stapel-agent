"""The ledger, job and checkpoint tables hold COPIES of CDN refs, never claims.

A prompt quotes its caller's media; the entity it was quoted from claims it.
Without ``CDN_EXEMPT_FIELDS`` core's ``cdn_claims_audit`` reports those copies
and exits 1 for every deployment that logs one.
"""
from io import StringIO

import pytest
from django.apps import apps
from django.core.management import call_command

from stapel_agent.models import (
    AnalysisJob,
    PromptLog,
    PromptSource,
    PromptStatus,
    ProviderCheckpoint,
)

# Absent below the stapel-core release that introduced CDN claims.
cdn_claims_audit = pytest.importorskip(
    "stapel_core.django.management.commands.cdn_claims_audit"
)

REF = "image/" + "a" * 64
TEXT = f"describe https://cdn.example.com/media/{REF} please"


def test_audit_passes_over_copied_refs(db):
    PromptLog.objects.create(
        source=PromptSource.LLM_FACADE,
        model="m",
        model_size="small",
        prompt=TEXT,
        system_prompt=TEXT,
        response=TEXT,
        status=PromptStatus.SUCCESS,
        error_message=TEXT,
        metadata={"refs": [REF]},
    )
    AnalysisJob.objects.create(key="job", document={"result": TEXT})
    ProviderCheckpoint.objects.create(
        key="k" * 64, surface="llm", value={"text": TEXT}
    )
    out = StringIO()

    # Raises CommandError(returncode=1) on any uncovered ref.
    call_command(cdn_claims_audit.Command(), stdout=out)

    assert "0 field(s) with refs outside a claim" in out.getvalue()


def test_every_free_form_column_has_a_decision():
    """A new text/JSON column must be exempted as a copy or claim its refs."""
    audited = {
        model.__name__: {f.name for f in cdn_claims_audit.audited_fields(model)}
        for model in apps.get_app_config("agent").get_models()
    }
    # What stays audited: identifiers and enumerations.
    assert audited == {
        "PromptLog": {
            "source",
            "model",
            "model_size",
            "status",
            "cost_basis",
            "user_id",
            "workspace_id",
        },
        "AnalysisJob": {"key", "fingerprint", "status"},
        "ProviderCheckpoint": {
            "key",
            "surface",
            "provider",
            "user_id",
            "workspace_id",
        },
    }
