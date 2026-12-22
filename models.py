"""
Agent domain: PromptLog — one row per LLM call (and the cache-by-prompt
store: a repeated identical prompt within CACHE_TTL is served from the
latest ``success`` row instead of calling the provider again).

Carries the full token ledger from system-design 7.16: input/output/
thinking/cache-read/cache-write tokens plus duration, so per-user and
per-source cost accounting needs no other table.

THE THREE COLUMNS THAT MAKE IT A METER
--------------------------------------
The token columns were here from the start and the table still could not
answer "what did user X cost us in March", for three separate reasons —
all closed in 0.12.0:

- **Who.** ``user_id`` existed but the comm functions had no way to carry
  one, and product traffic arrives over comm. Every row from real traffic
  read ``user_id = NULL``. ``workspace_id`` did not exist at all, so a
  team wallet had nothing to sum over.
- **How much.** ``pricing.cost_fields()`` computed ``{cost_usd,
  cost_basis}``, attached it to the response, and dropped it. Now it is
  stored, **as computed at call time** — see the note on ``cost_usd``.
- **How much audio.** A transcribe row recorded ``url:<host>`` and a
  wall-clock ``duration_ms``. STT bills per audio hour, so the largest
  spend path in a recordings product was structurally unauditable.
  ``audio_duration_ms`` is that billable quantity.
"""

import uuid

from django.db import models

from stapel_core.access import access


class PromptSource(models.TextChoices):
    LLM_FACADE = "llm_facade", "LLM Facade"
    TRANSLATE = "translate", "Translate"
    TRANSCRIBE = "transcribe", "Transcribe"
    DIARIZE = "diarize", "Diarize"
    SUMMARIZE = "summarize", "Summarize"
    EMBED = "embed", "Embed"
    RERANK = "rerank", "Rerank"
    GENERATE_IMAGE = "generate_image", "Generate Image"
    OTHER = "other", "Other"


class PromptStatus(models.TextChoices):
    SUCCESS = "success", "Success"
    FAILURE = "failure", "Failure"
    TIMEOUT = "timeout", "Timeout"
    ERROR = "error", "Error"


class CostBasis(models.TextChoices):
    """Which number ``cost_usd`` is — the whole point of storing it.

    The values are ``pricing.cost_fields()``'s verbatim, because a second
    vocabulary for one fact is a vocabulary that drifts. ``UNPRICED``
    exists so a row with no rate card stays visibly unknown instead of
    summing into a total as free.
    """

    PROVIDER_TICKS = "provider_ticks", "Reported by the provider"
    PRICING_ESTIMATE = "pricing_estimate", "Estimated from the rate card"
    UNPRICED = "unpriced", "No rate card — cost unknown"
    #: Served from a checkpoint — the call was made, the provider was
    #: not. ``cost_usd`` is a true 0, not an unknown: summing the column
    #: gives what was actually paid, and counting THESE rows gives what
    #: the checkpoint table saved. A meter that bills audio minutes must
    #: exclude this basis, or it bills the customer for a retry that cost
    #: nobody anything.
    CACHED = "cached", "Served from a checkpoint — no provider call"


@access.ops
class PromptLog(models.Model):
    """Immutable log of one LLM completion attempt.

    ``@access.ops`` (admin-suite AS-5): a delivery/audit-log-shaped ledger
    written exclusively by the ``services.py`` completion pipeline — nobody
    is expected to add/change/delete a row through the admin (enforced
    below by ``StapelModelAdmin`` reading this declaration).
    """

    CDN_EXEMPT_FIELDS = {
        "prompt": "caller's input copied into the call log; the source entity holds the claim",
        "system_prompt": "caller's instructions copied into the call log; the source entity holds the claim",
        "response": "model output logged after it went to the caller; whoever keeps it holds the claim",
        "error_message": "provider error that may quote the input; the source entity holds the claim",
        "metadata": "caller's tags and call facts; the source entity holds the claim",
    }

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    source = models.CharField(
        max_length=32, choices=PromptSource.choices, db_index=True
    )
    model = models.CharField(max_length=128)
    model_size = models.CharField(max_length=16)
    prompt = models.TextField()
    system_prompt = models.TextField(null=True, blank=True)
    response = models.TextField(null=True, blank=True)
    status = models.CharField(
        max_length=16, choices=PromptStatus.choices, db_index=True
    )
    error_message = models.TextField(null=True, blank=True)
    input_tokens = models.IntegerField(null=True, blank=True)
    output_tokens = models.IntegerField(null=True, blank=True)
    thinking_tokens = models.IntegerField(null=True, blank=True)
    cache_read_tokens = models.IntegerField(null=True, blank=True)
    cache_write_tokens = models.IntegerField(null=True, blank=True)
    duration_ms = models.IntegerField(null=True, blank=True)
    #: Billable audio length for the audio surfaces (transcribe,
    #: diarize) — the quantity an STT invoice is computed from. NOT
    #: ``duration_ms``, which is how long the call took us: a 60-minute
    #: recording transcribed in 14 seconds is 3_600_000 here and 14_000
    #: there, and billing wants the first. ``None`` when the provider
    #: reported no duration (the row is then not reconstructable, and
    #: ``transcribe`` says so in the log).
    audio_duration_ms = models.IntegerField(null=True, blank=True)
    #: USD for this one call, **as computed when the call was made**.
    #: Never recomputed: re-pricing a year-old row against today's rate
    #: card quietly restates history, and the ledger's job is to remember
    #: what was actually charged. ``cost_basis`` says what kind of number
    #: this is; 0.0 with ``cost_basis="unpriced"`` means unknown, not free.
    cost_usd = models.DecimalField(
        max_digits=16, decimal_places=8, null=True, blank=True
    )
    cost_basis = models.CharField(
        max_length=16, choices=CostBasis.choices, null=True, blank=True
    )
    user_id = models.CharField(max_length=64, null=True, blank=True, db_index=True)
    #: The tenant the call was made for. Separate from ``user_id`` because
    #: a team wallet and a person's usage are different questions. Erasure
    #: pseudonymizes both columns (``gdpr.erase_subject``): the counters
    #: and the cost survive, the person and the tenant stop being nameable.
    workspace_id = models.CharField(
        max_length=64, null=True, blank=True, db_index=True
    )
    metadata = models.JSONField(null=True, blank=True)
    created_at = models.DateTimeField(auto_now_add=True, db_index=True)

    class Meta:
        db_table = "agent_prompt_log"
        ordering = ["-created_at"]
        indexes = [
            # Short explicit name — auto-generated names exceed the 30-char
            # limit some backends enforce (models.E034).
            models.Index(
                fields=["source", "-created_at"], name="agent_source_created_idx"
            ),
            # The meter's own query: one tenant's spend over a period.
            models.Index(
                fields=["workspace_id", "-created_at"],
                name="agent_ws_created_idx",
            ),
        ]

    def __str__(self):
        return f"{self.source}/{self.model_size} [{self.status}] {self.model}"

    def save(self, *args, **kwargs):
        # The one choke point every ledger write passes: an insert inside a
        # metering scope carries the caller's context and is counted.
        from . import metering

        adding = self._state.adding
        if adding:
            metering.stamp(self)
        super().save(*args, **kwargs)
        if adding:
            metering.record(self)


@access.ops
class AnalysisJob(models.Model):
    """The state document of one staged analysis job, as a durable row.

    ``@access.ops``: written by the stage runner, read by a poller. Nobody
    edits a job by hand — the document is a snapshot of work, and a hand
    edit would describe work that never happened.

    ``document`` is the whole state, stored as one JSON value rather than
    spread over columns. It is what the endpoint returns verbatim, so the
    shape a caller reads and the shape the runner writes cannot drift; the
    two columns beside it are denormalised only so the common queries
    ("which jobs are running", "is this the fingerprint I asked about")
    need no JSON traversal.
    """

    CDN_EXEMPT_FIELDS = {
        "document": "snapshot derived from the analysed entity; that entity holds the claim",
    }

    key = models.CharField(max_length=200, primary_key=True)
    fingerprint = models.CharField(max_length=200, blank=True, default="", db_index=True)
    status = models.CharField(max_length=16, blank=True, default="", db_index=True)
    document = models.JSONField(default=dict, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True, db_index=True)

    class Meta:
        db_table = "agent_analysis_job"
        ordering = ["-updated_at"]

    def __str__(self):
        return f"{self.key} [{self.status}]"


@access.ops
class ProviderCheckpoint(models.Model):
    """The result of one PAID provider call, stored under its input key.

    See :mod:`stapel_agent.checkpoint` for the rule. The short version:
    the provider has answered, the money is gone, and everything that
    happens next (post-processing, the reply, a handoff PUT) is allowed
    to fail and be retried without buying the same answer again.

    ``@access.ops``: written by the services pipeline, read by it, and
    never edited — a hand-edited checkpoint is a lie about what a
    provider returned, which is worse than no checkpoint at all.

    ``value`` is the surface's own payload (a NormalizedTranscript dict,
    a completion's text + usage, an embedding batch). It is CUSTOMER
    CONTENT with a short life: ``checkpoint.purge_expired`` deletes rows
    past their window and ``gdpr.erase_subject`` deletes a subject's
    outright — a cache of transcripts nobody deletes is the same audit
    finding PromptLog already had (AGENT-02).

    The key is a sha256, so the row is addressed by content; the two id
    columns are here for erasure and for "whose spend did this save",
    never for the lookup (scope is already inside the key).
    """

    CDN_EXEMPT_FIELDS = {
        "value": "short-lived copy of a provider result; the caller holds the claim",
    }

    key = models.CharField(max_length=64, primary_key=True)
    surface = models.CharField(max_length=32, db_index=True)
    provider = models.CharField(max_length=128, blank=True, default="")
    value = models.JSONField(default=dict, blank=True)
    user_id = models.CharField(max_length=64, null=True, blank=True, db_index=True)
    workspace_id = models.CharField(
        max_length=64, null=True, blank=True, db_index=True
    )
    created_at = models.DateTimeField(auto_now_add=True, db_index=True)

    class Meta:
        db_table = "agent_provider_checkpoint"
        ordering = ["-created_at"]
        indexes = [
            models.Index(
                fields=["surface", "-created_at"], name="agent_ckpt_surface_idx"
            ),
        ]

    def __str__(self):
        return f"{self.surface}:{self.key[:12]} ({self.provider})"
