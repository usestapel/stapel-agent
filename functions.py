"""comm Function providers of the agent module.

Registered from ``AgentConfig.ready()`` (importing this module is enough:
re-imports are no-ops and re-registering the same handler object is
idempotent). Other modules call these by name via ``stapel_core.comm.call``
— no import of this package needed, and in a monolith the call is
in-process without HTTP:

    from stapel_core.comm import call

    call("llm.translate", {"from_lang": "auto", "to": "de", "entries": {...}})
"""
import functools
import logging

from stapel_core.comm import function

from . import claude_models, metering
from .summary import PURPOSE_GUIDANCE_MAX_CHARS, PURPOSE_LABEL_MAX_CHARS

logger = logging.getLogger(__name__)

# ─── Identity, and why every schema below carries it ──────────────────
#
# These schemas are ``additionalProperties: false``, and product traffic
# reaches this package ONLY over comm. So until 0.12.0 there was no way for
# a caller to say who a call was for: `PromptLog.user_id` existed, the HTTP
# views filled it, and every row written by a real pipeline stage read NULL.
# The token columns were complete and the table could still not answer "what
# did this customer cost us" — a meter with no subject.
#
# Both fields are OPTIONAL, and that is a compatibility promise, not
# indecision: a payload that omits them stays valid, so no existing host
# breaks and adoption is per-call-site. They are RECORDED ONLY — nothing in
# this package authorises, entitles, debits or rate-limits on them. Metering
# is not billing, and a library that quietly started enforcing on an id it
# was handed for accounting would be the worse surprise.
IDENTITY_PROPERTIES = {
    "user_id": {
        "type": "string",
        "description": "Who this call is for — recorded on the PromptLog "
        "row so per-user cost is answerable. Opaque to this package: any "
        "id shape the host uses. Optional; omitting it leaves the row "
        "unattributed, never rejected.",
    },
    "workspace_id": {
        "type": "string",
        "description": "Which tenant this call is for — recorded on the "
        "PromptLog row so per-workspace cost is answerable without "
        "summing over its members. Optional, opaque, recorded only.",
    },
}


#: ``context`` rides beside the identity pair on every metered ``llm.*``
#: request: stored on each PromptLog row as ``metadata.context``.
ATTRIBUTION_PROPERTIES = {
    **IDENTITY_PROPERTIES,
    "context": metering.CONTEXT_SCHEMA,
}


def _metered(handler):
    """Run *handler* inside a metering scope; the reply gains ``metering``.

    ``metering`` sums every ledger row the call wrote (a fallback chain, a
    map-reduce, a retry): ``{provider, model, cost_usd, cost_basis,
    priced_by, input_tokens, output_tokens, thinking_tokens,
    cache_read_tokens, cache_write_tokens, audio_duration_ms, duration_ms,
    fallback_used, calls}``. Absent when the call wrote no row (refused
    before any provider was asked). The task path reuses these handlers,
    so task results carry it too.
    """

    @functools.wraps(handler)
    def wrapper(payload: dict) -> dict:
        with metering.scope(payload.get("context")) as meter:
            reply = handler(payload)
        if isinstance(reply, dict):
            summary = meter.summary(fallback_used=bool(reply.get("fallback_used")))
            if summary is not None:
                reply = {**reply, "metering": summary}
        return reply

    return wrapper


def _identity_kwargs(payload: dict) -> dict:
    """The optional attribution pair, as service kwargs.

    ``payload.get`` rather than a required read, in one place, so that
    "absent stays valid" is a property of the code and not of eight
    call sites remembering to spell it the same way.
    """
    return {
        "user_id": payload.get("user_id"),
        "workspace_id": payload.get("workspace_id"),
    }


IMAGE_ITEM_SCHEMA = {
    "type": "object",
    "properties": {
        "url": {"type": "string", "description": "Fetchable image URL."},
        "data_b64": {
            "type": "string",
            "description": "Base64-encoded image bytes — raw bytes never "
            "travel over comm.",
        },
        "mime": {
            "type": "string",
            "description": "Content type for data_b64 (default image/png).",
        },
    },
    "oneOf": [{"required": ["url"]}, {"required": ["data_b64"]}],
    "additionalProperties": False,
}

#: One entry of ``user_content_blocks``: an Anthropic Messages API text
#: content block, passed to the vendor as it is. ``cache_control`` is the
#: point of the field - a plain ``prompt`` string has nowhere to carry it,
#: so the shared prefix (a meeting's transcript asked several questions) was
#: billed in full on every call. No ``ttl`` is the API's 5-minute default.
CONTENT_BLOCK_SCHEMA = {
    "type": "object",
    "properties": {
        "type": {"type": "string", "enum": ["text"]},
        "text": {"type": "string"},
        "cache_control": {
            "type": "object",
            "properties": {
                "type": {"type": "string", "enum": ["ephemeral"]},
                "ttl": {"type": "string", "enum": ["5m", "1h"]},
            },
            "required": ["type"],
            "additionalProperties": False,
        },
    },
    "required": ["type", "text"],
    "additionalProperties": False,
}

COMPLETE_SCHEMA = {
    "type": "object",
    "properties": {
        "prompt": {
            "type": "string",
            "description": "The user prompt. Exactly one of prompt / "
            "user_content_blocks.",
        },
        "user_content_blocks": {
            "type": "array",
            "minItems": 1,
            "items": CONTENT_BLOCK_SCHEMA,
            "description": "The user turn as Anthropic text content blocks, "
            "sent verbatim, so a block's cache_control reaches the API "
            "(prompt caching: a prefix shared by several calls is billed in "
            "full once and at the cache-read rate after). Instead of prompt, "
            "never with it, and not with images. Only providers with "
            "supports_content_blocks (the anthropic provider) serve it; any "
            "other declines the call. The checkpoint key covers the blocks, "
            "cache_control included.",
        },
        "model": {
            "type": "string",
            "enum": ["small", "medium", "large", "xlarge", *claude_models.EXACT_IDS],
            "description": "A model size, mapped via STAPEL_AGENT['MODELS'], or "
            "an exact Claude model id from the model table (0.45.0). An exact "
            "id is held to the size the host configured for it, or to the "
            "largest size when none does.",
        },
        "system_prompt": {
            "type": "string",
            "description": "Replaces the built-in JSON-API system prompt.",
        },
        "provider": {
            "type": "string",
            "description": "Provider name from STAPEL_AGENT['PROVIDERS']; "
            "defaults to DEFAULT_PROVIDER.",
        },
        "images": {
            "type": "array",
            "items": IMAGE_ITEM_SCHEMA,
            "description": "Vision input — the provider must support "
            "image content blocks. Each entry carries a URL or base64 "
            "payload; raw bytes never travel over comm.",
        },
        "role": {
            "type": "string",
            "description": "Opaque caller tag — e.g. the calling role in "
            "a multi-role pipeline. Carried for provider routing, override "
            "providers and observability; the default completion pipeline "
            "ignores it.",
        },
        "max_tokens": {
            "type": "integer",
            "minimum": 1,
            "description": "Per-call output-token cap overriding the "
            "configured STAPEL_AGENT['MAX_TOKENS'] — long structured "
            "outputs raise it, short ones bound cost. Ignored (with a "
            "logged warning) by providers without supports_max_tokens.",
        },
        "schema": {
            "type": "object",
            "description": "JSON Schema that CONSTRAINS the decoder, rather "
            "than asking for JSON in prose. Without this, a caller in another "
            "service could only ask nicely — structured output existed "
            "in-process and stopped at the service boundary, which is the one "
            "place a malformed answer is hardest to recover from. A provider "
            "that cannot constrain output fails the call instead of quietly "
            "answering the prose way. Pass the schema as pydantic emits it: "
            "the transport applies the strict-subset transform itself.",
        },
        "idempotency_key": {
            "type": "string",
            "description": "The caller's name for THIS ATTEMPT at a job "
            "— a task id, a stage id. Given, the provider's answer is "
            "checkpointed under it and a retry of the same attempt is "
            "served from the checkpoint at cost 0 instead of being "
            "generated again. Omitted (the default), every call reaches "
            "the provider: a completion is sampled, and two deliberate "
            "asks must be allowed to differ.",
        },
        "thinking": {
            "type": "string",
            "enum": ["disabled", "adaptive", "between_tools"],
            "description": "Steer a reasoning model's hidden thinking "
            "budget. ``disabled`` turns thinking off (the model answers inside "
            "``max_tokens`` with no thinking) and is sent as the value that "
            "model accepts: ``between_tools`` on Claude Sonnet 5.5, which takes "
            "it at effort ``high`` or lower. A model that cannot turn thinking "
            "off is refused before the call. ``adaptive`` lets the model draw "
            "from the ``max_tokens`` budget as it needs, the API default on "
            "models that think by default. ``between_tools`` is the Sonnet 5.5 "
            "value itself. Omitted leaves the field off the wire entirely; a "
            "backend without ``supports_thinking`` ignores the value with a "
            "logged warning (as unsupported ``max_tokens`` is). The checkpoint "
            "key covers it, so two calls that differ only here get two "
            "answers.",
        },
        "effort": {
            "type": "string",
            "enum": list(claude_models.EFFORT_LEVELS),
            "description": "How much work the model puts into the response, "
            "sent as output_config.effort. Omitted leaves it off the wire (the "
            "model's default level applies). A level the model does not take, "
            "and a backend without ``supports_effort``, are refused or ignored "
            "with a logged warning. The checkpoint key covers it.",
        },
        **ATTRIBUTION_PROPERTIES,
    },
    "required": ["model"],
    # Exactly one way to say what the user turn is (0.44.0). Both at once
    # would leave the provider to pick one and drop the other silently.
    "oneOf": [{"required": ["prompt"]}, {"required": ["user_content_blocks"]}],
    # Images ride in the content array the provider builds around a TEXT
    # prompt; merging them into caller-made blocks is not specified yet.
    "not": {"required": ["images", "user_content_blocks"]},
    "additionalProperties": False,
}

TRANSLATE_SCHEMA = {
    "type": "object",
    "properties": {
        "from_lang": {
            "type": "string",
            "description": "Source language code, or 'auto' to auto-detect.",
        },
        "to": {"type": "string", "description": "Target language code."},
        "entries": {
            "type": "object",
            "additionalProperties": {"type": "string"},
            "description": "Mapping of keys to source-language strings.",
        },
        **ATTRIBUTION_PROPERTIES,
    },
    "required": ["from_lang", "to", "entries"],
    "additionalProperties": False,
}


@function("llm.complete", schema=COMPLETE_SCHEMA)
@_metered
def llm_complete(payload: dict) -> dict:
    """JSON LLM completion — same result dict as ``POST api/v1/llm/complete``.

    Payload: ``{"prompt": str, "model": "small"|"medium"|"large"|"xlarge",
    "system_prompt"?: str, "provider"?: str, "images"?: [{"url"} |
    {"data_b64", "mime"?}], "role"?: str, "max_tokens"?: int,
    "user_id"?: str, "workspace_id"?: str}``. ``role``
    is an opaque caller tag (multi-role pipelines address
    providers/observability by it) and is ignored here; ``max_tokens`` is
    a per-call output-token cap overriding the configured ``MAX_TOKENS``.
    ``user_content_blocks`` (0.44.0) replaces ``prompt`` with a list of
    text blocks that keep their ``cache_control`` (exactly one of the two).
    Returns ``{"status": "ok"|"failure",
    "result"?: object, "comment"?: str, "reason"?: str, "usage"?: {...}}``.
    """
    from . import services
    from .images.base import ImageRef

    try:
        images = [ImageRef.from_payload(i) for i in payload.get("images") or []]
    except (ValueError, TypeError) as exc:
        # Base64 validity is beyond JSON Schema — degrade to the failure
        # envelope instead of leaking a decode traceback through comm.
        return {"status": "failure", "reason": f"Invalid image payload: {exc}"}

    return services.complete_json(
        payload.get("prompt") or "",
        payload["model"],
        system_prompt=payload.get("system_prompt"),
        provider=payload.get("provider"),
        images=images or None,
        max_tokens=payload.get("max_tokens"),
        schema=payload.get("schema"),
        idempotency_key=payload.get("idempotency_key"),
        thinking=payload.get("thinking"),
        effort=payload.get("effort"),
        user_content_blocks=payload.get("user_content_blocks"),
        **_identity_kwargs(payload),
    )


@function("llm.translate", schema=TRANSLATE_SCHEMA)
@_metered
def llm_translate(payload: dict) -> dict:
    """Key-value translation — same result dict as ``POST api/v1/llm/translate``.

    Payload: ``{"from_lang": str, "to": str, "entries": {key: text},
    "user_id"?: str, "workspace_id"?: str}``.
    Returns ``{"status": "ok", "result": {key: translated}}`` or
    ``{"status": "failure", "reason": str}``.
    """
    from . import services

    return services.translate(
        payload["from_lang"],
        payload["to"],
        payload["entries"],
        **_identity_kwargs(payload),
    )


TRANSCRIBE_SCHEMA = {
    "type": "object",
    "properties": {
        "audio_url": {
            "type": "string",
            "description": "Fetchable audio URL (presigned S3/MinIO GET). "
            "comm carries URLs only, never raw bytes.",
        },
        "language": {
            "type": "string",
            "description": "BCP-47 hint; omit for auto-detect.",
        },
        "diarization": {
            "type": "boolean",
            "description": "Ask the provider for speaker labels.",
        },
        "provider": {
            "type": "string",
            "description": "Pin one STT provider (no fallback).",
        },
        "timeout_seconds": {
            "type": "integer",
            "minimum": 1,
            "description": "Hard cap on one provider's submit+poll cycle.",
        },
        "audio_content_hash": {
            "type": "string",
            "description": "Content hash of the audio this URL points at "
            "(``sha256:<hex>``). It is the identity of the media, and the "
            "first component of the checkpoint key that makes a retry "
            "free: without it a caller whose reply failed pays the "
            "provider again. Pass the hash you computed when you stored "
            "the object — the agent will not download a second copy to "
            "compute one.",
        },
        "audio_duration_ms": {
            "type": "integer",
            "minimum": 0,
            "description": "How much audio is being SUBMITTED. This, not "
            "the transcript's own duration, is what the ledger meters: "
            "several providers report the last word's end timestamp, so "
            "trailing silence and an empty transcript would otherwise "
            "meter as less than was billed. Omitted, the agent measures "
            "local media and falls back to the provider's number.",
        },
        "audio_offset_ms": {
            "type": "integer",
            "minimum": 0,
            "description": "Where this audio sits inside a LONGER "
            "recording, in milliseconds. Pass it only when you are "
            "submitting a piece of something: the checkpoint key is "
            "derived from the audio's content, and two chunks of a "
            "repeated passage (a looped fixture, a tone, a silence) are "
            "byte-identical, so without an offset the second call is "
            "served the first one's transcript — with the first one's "
            "timestamps, and a hole where the second chunk should be. "
            "Omit it for a whole recording.",
        },
        "keyterms": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Normalized vocabulary-bias terms (plain "
            "strings, no weight syntax). Adapters map them onto their "
            "provider's biasing parameter; per-provider limits truncate "
            "(counted in the transcript's biasing block), never fail.",
        },
        "provider_options": {
            "type": "object",
            "description": "Free-form per-provider passthrough, applied "
            "AFTER the adapter's own request params — pin provider "
            "specifics without a core release. Unknown keys go to the "
            "provider as-is.",
        },
        "transcript_put_url": {
            "type": "string",
            "description": "Presigned PUT the agent writes the transcript "
            "to. Supplied, the reply carries a REFERENCE (transcript_ref) "
            "plus counts instead of the transcript body — the mirror image "
            "of audio_url, and the only shape that survives a broker: a "
            "long meeting's transcript does not fit one message. Omitted, "
            "the transcript comes back inline (HTTP callers, monoliths).",
        },
        "transcript_key": {
            "type": "string",
            "description": "The caller's own key for that object, echoed "
            "back as transcript_ref.key. Echoed, never parsed out of the "
            "presigned URL — the key layout is the caller's business.",
        },
        **ATTRIBUTION_PROPERTIES,
    },
    "required": ["audio_url"],
    "additionalProperties": False,
}

SUMMARIZE_SCHEMA = {
    "type": "object",
    "properties": {
        "text": {"type": "string", "description": "Plain text to summarize."},
        "transcript": {
            "type": "object",
            "description": "A NormalizedTranscript dict (llm.transcribe output).",
        },
        "language": {
            "type": "string",
            "description": "Language to respond in; defaults to the input's.",
        },
        "model": {
            "type": "string",
            "enum": ["small", "medium", "large", "xlarge"],
            "description": "Model size (default medium).",
        },
        "provider": {
            "type": "string",
            "description": "LLM provider name from STAPEL_AGENT['PROVIDERS'].",
        },
        "idempotency_key": {
            "type": "string",
            "description": "Identity of the CONTENT being summarized (a "
            "transcript hash, say). It checkpoints each part of the "
            "map-reduce, so a retried task resumes where the money "
            "stopped instead of re-buying every chunk. Without it every "
            "attempt pays in full.",
        },
        "purpose_guidance": {
            "type": "string",
            "maxLength": PURPOSE_GUIDANCE_MAX_CHARS,
            "description": "What this recording type needs from the summary, "
            "from the host's own texts. Sent only together with "
            "purpose_label: alone it changes nothing. Added to the "
            "single-shot and merge system prompts, never to the chunk "
            "prompts. Put a digest of it in idempotency_key.",
        },
        "purpose_label": {
            "type": "string",
            "maxLength": PURPOSE_LABEL_MAX_CHARS,
            "description": "The recording type the uploader chose, as the "
            "model should read it. Sent only together with "
            "purpose_guidance: alone it changes nothing. Added to every "
            "system prompt (the chunk prompts get only this line).",
        },
        "speaker_names": {
            "type": "boolean",
            "description": "Also return the names the transcript states for "
            "its speaker labels (speaker_name_guesses: speaker, "
            "suggested_name, evidence_text, confidence), from the same call. "
            "Model output: check the label and the quote before showing it. "
            "Off by default; off, the prompts are unchanged.",
        },
        **ATTRIBUTION_PROPERTIES,
    },
    "oneOf": [{"required": ["text"]}, {"required": ["transcript"]}],
    "additionalProperties": False,
}


def transcript_summary(transcript: dict) -> dict:
    """The bounded facts about a transcript, for a reply that carries a key.

    Everything here is a scalar or a count except ``speakers_detected``,
    which is one short label per speaker in the room. Nothing in it grows
    with the length of the meeting — that is the property that makes the
    reference reply safe to send over any transport.
    """
    words = transcript.get("words") or []
    utterances = transcript.get("utterances") or []
    return {
        "provider": transcript.get("provider"),
        "language": transcript.get("language"),
        "duration_seconds": transcript.get("duration_seconds"),
        "words": len(words),
        "utterances": len(utterances),
        "speakers_detected": list(transcript.get("speakers_detected") or []),
        "biasing": transcript.get("biasing"),
    }


@function("llm.transcribe", schema=TRANSCRIBE_SCHEMA)
@_metered
def llm_transcribe(payload: dict) -> dict:
    """Speech-to-text. Returns the transcript, or a reference to it.

    Payload: ``{"audio_url": str, "language"?, "diarization"?,
    "provider"?, "timeout_seconds"?, "keyterms"?: [str],
    "provider_options"?: {...}, "transcript_put_url"?: str,
    "transcript_key"?: str, "user_id"?: str, "workspace_id"?: str}``.
    ``keyterms`` is the generic vocabulary-biasing seam (plain terms;
    providers without support report ``biasing.applied: false`` instead
    of failing); ``provider_options`` passes provider-specific params
    through as-is, after the adapter's own.

    TWO REPLY SHAPES, CHOSEN BY THE CALLER — never by the size of the
    answer, which is what makes this a contract rather than a threshold:

    * ``transcript_put_url`` given — the transcript is written there and
      the reply is ``{"status": "ok", "transcript_ref": {"key", "bytes",
      "sha256", "content_type"}, "transcript_meta": {...counts...},
      "provider_used", "model", "diar_model", "fallback_used"}``. Bounded whatever the meeting's
      length. This is the shape a broker-backed deployment must use: a
      2h28m transcript is 8.6 MB and NATS refuses to carry it.
    * omitted — ``{"status": "ok", "transcript": {...}, "provider_used",
      "fallback_used"}``, the HTTP view's shape, for in-process callers
      and ``POST api/v1/llm/transcribe``.

    Failure is always ``{"status": "failure", "reason": str}``, and a
    handoff that could not be written is a failure — never a silent
    fallback to the inline shape, which would put the outage back exactly
    where it was. The transcript carries ``biasing: {"applied",
    "terms_sent", "terms_truncated"} | null`` — counts only, never the
    term strings.
    """
    from . import services
    from .stt.base import AudioRef

    result = services.transcribe(
        AudioRef(url=payload["audio_url"]),
        language=payload.get("language"),
        diarization=bool(payload.get("diarization", False)),
        provider=payload.get("provider"),
        timeout_seconds=payload.get("timeout_seconds"),
        keyterms=payload.get("keyterms"),
        provider_options=payload.get("provider_options"),
        audio_content_hash=payload.get("audio_content_hash"),
        audio_duration_ms=payload.get("audio_duration_ms"),
        audio_offset_ms=payload.get("audio_offset_ms"),
        **_identity_kwargs(payload),
    )

    put_url = payload.get("transcript_put_url")
    if not put_url or result.get("status") != "ok":
        return result

    from .handoff import HandoffError, put_json_or_raise

    transcript = result.get("transcript") or {}
    try:
        ref = put_json_or_raise(
            put_url, transcript, key=str(payload.get("transcript_key") or "")
        )
    except HandoffError as exc:
        # The transcription itself succeeded and is already paid for, so say
        # precisely what failed. The caller's stage treats this as retryable:
        # a fresh presigned URL is one of the two things that fixes it.
        #
        # RETRYING THIS IS NOW FREE, which is what makes it safe to keep
        # retryable. The transcript was written to the checkpoint before
        # this line ran, so the retry — same audio_content_hash, same
        # provider, same language — is served from there at
        # cost_basis="cached" and only the PUT is attempted again. Before
        # 0.24.0 this exact branch is what bought one 148-minute
        # recording six times.
        logger.warning("llm.transcribe: transcript handoff failed: %s", exc)
        return {"status": "failure", "reason": f"transcript_handoff_failed: {exc}"}

    return {
        "status": "ok",
        "transcript_ref": ref,
        "transcript_meta": transcript_summary(transcript),
        "provider_used": result.get("provider_used"),
        "model": result.get("model"),
        "diar_model": result.get("diar_model"),
        "fallback_used": bool(result.get("fallback_used")),
        # Bounded by construction (a verdict and a handful of check
        # strings), so it rides the reference reply too — a caller that
        # gets a KEY instead of a transcript still learns the transcript
        # has a hole in it, which is the one reply shape where it could
        # not find out for itself without another round trip.
        "qa": result.get("qa"),
    }


DIARIZE_SCHEMA = {
    "type": "object",
    "properties": {
        "audio_url": {
            "type": "string",
            "description": "Fetchable audio URL (presigned S3/MinIO GET). "
            "comm carries URLs only, never raw bytes.",
        },
        "num_speakers": {
            "type": "integer",
            "minimum": 1,
            "description": "Exact speaker count hint; omit to let the "
            "provider decide. Bound hints (min_speakers/max_speakers) "
            "travel via provider_options and are mutually exclusive with "
            "the exact count.",
        },
        "provider": {
            "type": "string",
            "description": "Diarization provider name from "
            "STAPEL_AGENT['DIARIZATION_PROVIDERS'].",
        },
        "timeout_seconds": {
            "type": "integer",
            "minimum": 1,
            "description": "Hard cap on the diarization request.",
        },
        "audio_content_hash": {
            "type": "string",
            "description": "Content hash of the audio (``sha256:<hex>``) "
            "— the checkpoint key that makes a retry of this priced call "
            "free. See the same field on llm.transcribe.",
        },
        "audio_offset_ms": {
            "type": "integer",
            "minimum": 0,
            "description": "Where this audio sits inside a LONGER "
            "recording, in milliseconds. Pass it only when you are "
            "submitting a piece of something: the checkpoint key is "
            "derived from the audio's content, and two chunks of a "
            "repeated passage (a looped fixture, a tone, a silence) are "
            "byte-identical, so without an offset the second call is "
            "served the first one's transcript — with the first one's "
            "timestamps, and a hole where the second chunk should be. "
            "Omit it for a whole recording.",
        },
        "provider_options": {
            "type": "object",
            "description": "Free-form per-provider passthrough, applied "
            "AFTER the adapter's own request params — pin provider "
            "specifics without a core release. Unknown keys go to the "
            "provider as-is.",
        },
        **ATTRIBUTION_PROPERTIES,
    },
    "required": ["audio_url"],
    "additionalProperties": False,
}


@function("llm.diarize", schema=DIARIZE_SCHEMA)
@_metered
def llm_diarize(payload: dict) -> dict:
    """Speaker diarization — same result dict as ``POST api/v1/llm/diarize``.

    Payload: ``{"audio_url": str, "num_speakers"?: int, "provider"?,
    "timeout_seconds"?, "provider_options"?: {...}, "user_id"?: str,
    "workspace_id"?: str}``. Returns
    ``{"status": "ok", "diarization": {"provider", "duration_seconds",
    "turns": [{"speaker", "start", "end", "confidence"}],
    "speakers_detected", "raw"}, "provider_used": str}`` or ``{"status":
    "failure", "reason": str}``. Turns are WHO-spoke-WHEN only — fusing
    them with STT words (merge policy) is the caller's job.
    """
    from . import services
    from .stt.base import AudioRef

    return services.diarize(
        AudioRef(url=payload["audio_url"]),
        num_speakers=payload.get("num_speakers"),
        provider=payload.get("provider"),
        timeout_seconds=payload.get("timeout_seconds"),
        provider_options=payload.get("provider_options"),
        audio_content_hash=payload.get("audio_content_hash"),
        audio_offset_ms=payload.get("audio_offset_ms"),
        **_identity_kwargs(payload),
    )


EMBED_SCHEMA = {
    "type": "object",
    "properties": {
        "texts": {
            "type": "array",
            "items": {"type": "string"},
            "minItems": 1,
            "description": "Batch of texts to embed. Output vectors "
            "preserve this order. Empty batches and empty strings are "
            "rejected.",
        },
        "model": {
            "type": "string",
            "description": "Concrete embedding model name (NOT a size "
            "alias like llm.complete's) overriding the registration pin / "
            "the provider's configured default. The caller owns its "
            "embedding SPACE: vectors from different models are not "
            "comparable, so an indexer that stamps rows with a model and "
            "filters searches by it must be able to ask for that exact "
            "model. Providers that cannot select one (single-model "
            "self-hosted servers) ignore it and report what actually ran "
            "in embeddings.model — the response is the attribution, never "
            "the request.",
        },
        "provider": {
            "type": "string",
            "description": "Embedding provider name from "
            "STAPEL_AGENT['EMBEDDING_PROVIDERS'].",
        },
        "timeout_seconds": {
            "type": "integer",
            "minimum": 1,
            "description": "Hard cap on the embeddings request.",
        },
        "provider_options": {
            "type": "object",
            "description": "Free-form per-provider passthrough, applied "
            "AFTER the adapter's own request params — pin provider "
            "specifics without a core release. Unknown keys go to the "
            "provider as-is.",
        },
        **ATTRIBUTION_PROPERTIES,
    },
    "required": ["texts"],
    "additionalProperties": False,
}


@function("llm.embed", schema=EMBED_SCHEMA)
@_metered
def llm_embed(payload: dict) -> dict:
    """Text embeddings — same result dict as ``POST api/v1/llm/embed``.

    Payload: ``{"texts": [str, ...], "model"?, "provider"?,
    "timeout_seconds"?, "provider_options"?: {...}, "user_id"?: str,
    "workspace_id"?: str}``. ``model`` is a
    concrete model name (unlike ``llm.complete``'s size alias) that
    overrides the registration pin / configured default — vector-index
    callers pin the model their stored space was built with. Returns
    ``{"status": "ok", "embeddings": {"provider", "model", "dim",
    "vectors": [[...], ...], "usage", "raw"}, "provider_used": str}``
    (vectors in input order) or ``{"status": "failure", "reason": str}``;
    ``embeddings.model`` is what ACTUALLY ran, which is what an indexer
    must stamp its rows with. The ledger records counts/usage only —
    never the texts, never the vectors.
    """
    from . import services

    return services.embed(
        payload["texts"],
        model=payload.get("model"),
        provider=payload.get("provider"),
        timeout_seconds=payload.get("timeout_seconds"),
        provider_options=payload.get("provider_options"),
        **_identity_kwargs(payload),
    )


RERANK_SCHEMA = {
    "type": "object",
    "properties": {
        "query": {
            "type": "string",
            "minLength": 1,
            "description": "The query the documents are scored against.",
        },
        "documents": {
            "type": "array",
            "items": {"type": "string"},
            "minItems": 1,
            "description": "Candidate documents. Result indexes point "
            "into this list — the caller joins back positionally; the "
            "documents never round-trip in the response. Empty batches "
            "and empty strings are rejected.",
        },
        "top_n": {
            "type": "integer",
            "minimum": 1,
            "description": "Keep only the N best-scored results "
            "(applied after the sort). Omit to score every document.",
        },
        "provider": {
            "type": "string",
            "description": "Rerank provider name from "
            "STAPEL_AGENT['RERANK_PROVIDERS'].",
        },
        "timeout_seconds": {
            "type": "integer",
            "minimum": 1,
            "description": "Hard cap on the rerank request.",
        },
        "provider_options": {
            "type": "object",
            "description": "Free-form per-provider passthrough, applied "
            "AFTER the adapter's own request params — pin provider "
            "specifics without a core release. Unknown keys go to the "
            "provider as-is.",
        },
        **ATTRIBUTION_PROPERTIES,
    },
    "required": ["query", "documents"],
    "additionalProperties": False,
}


@function("llm.rerank", schema=RERANK_SCHEMA)
@_metered
def llm_rerank(payload: dict) -> dict:
    """Rerank — same result dict as ``POST api/v1/llm/rerank``.

    Payload: ``{"query": str, "documents": [str, ...], "top_n"?,
    "provider"?, "timeout_seconds"?, "provider_options"?: {...},
    "user_id"?: str, "workspace_id"?: str}``.
    Returns ``{"status": "ok", "rerank": {"provider", "model",
    "results": [{"index", "score"}, ...], "usage", "raw"},
    "provider_used": str}`` (results sorted by score descending, index =
    position in the input documents list) or ``{"status": "failure",
    "reason": str}``. The ledger records counts/usage only — never the
    query, never the document texts.
    """
    from . import services

    return services.rerank(
        payload["query"],
        payload["documents"],
        top_n=payload.get("top_n"),
        provider=payload.get("provider"),
        timeout_seconds=payload.get("timeout_seconds"),
        provider_options=payload.get("provider_options"),
        **_identity_kwargs(payload),
    )


STT_CATALOG_SCHEMA = {
    "type": "object",
    "properties": {},
    "additionalProperties": False,
}


@function("llm.stt_catalog", schema=STT_CATALOG_SCHEMA)
def llm_stt_catalog(payload: dict) -> dict:
    """STT catalogue — the addressable speech-to-text surface.

    Takes no arguments (``{}``). Returns ``{"status": "ok", "providers":
    [{"name", "available", "model", "pinned_model", "supports_diarization",
    "supports_keyterms", "supported_languages", "cost_per_hour"}...],
    "default_provider": str,
    "fallback_chain": [str], "language_routes": {lang: [str]}}``, with
    ``"explicit_fallbacks": {pinned: [str]}`` only when the host set
    ``STT_EXPLICIT_FALLBACKS`` (0.46.0). ``model`` is each registration's
    effective model — the per-registration
    ``speech_model`` pin when set, else the provider's configured default;
    ``pinned_model`` flags which is which. Callers use this to discover
    which ``provider`` names ``llm.transcribe`` will accept and what each
    would run, without a transcription round-trip.
    """
    from . import services

    return services.stt_catalog()


@function("llm.summarize", schema=SUMMARIZE_SCHEMA)
@_metered
def llm_summarize(payload: dict) -> dict:
    """Summarization — same result dict as ``POST api/v1/llm/summarize``.

    Payload carries exactly one of ``text`` / ``transcript`` (a
    NormalizedTranscript dict), plus the optional ``user_id`` /
    ``workspace_id`` attribution pair. Returns ``{"status": "ok", "summary":
    str, "usage": {...}}`` or ``{"status": "failure", "reason": str}``.
    """
    from . import services

    return services.summarize(
        payload["text"] if "text" in payload else payload["transcript"],
        language=payload.get("language"),
        model_size=payload.get("model") or "medium",
        provider=payload.get("provider"),
        idempotency_key=payload.get("idempotency_key"),
        purpose_guidance=payload.get("purpose_guidance"),
        purpose_label=payload.get("purpose_label"),
        speaker_names=bool(payload.get("speaker_names", False)),
        **_identity_kwargs(payload),
    )


GENERATE_IMAGE_SCHEMA = {
    "type": "object",
    "properties": {
        "prompt": {
            "type": "string",
            "description": "Text description of the desired image(s).",
        },
        "size": {
            "type": "string",
            "description": "\"WxH\" size string (default 1024x1024).",
        },
        "n": {
            "type": "integer",
            "minimum": 1,
            "maximum": 10,
            "description": "Number of images (default 1).",
        },
        "provider": {
            "type": "string",
            "description": "Image provider name from "
            "STAPEL_AGENT['IMAGE_PROVIDERS']; defaults to "
            "DEFAULT_IMAGE_PROVIDER.",
        },
        "timeout_seconds": {
            "type": "integer",
            "minimum": 1,
            "description": "Hard cap on the generation request.",
        },
        "idempotency_key": {
            "type": "string",
            "description": "The caller's name for THIS ATTEMPT at a job. "
            "Given, the generated images are checkpointed under it and a "
            "retry of the same attempt is served from the checkpoint at "
            "cost 0. Omitted, every call generates: two deliberate asks "
            "for the same prompt must be allowed to differ.",
        },
        **ATTRIBUTION_PROPERTIES,
    },
    "required": ["prompt"],
    "additionalProperties": False,
}


@function("llm.generate_image", schema=GENERATE_IMAGE_SCHEMA)
@_metered
def llm_generate_image(payload: dict) -> dict:
    """Image generation — same result dict as
    ``POST api/v1/llm/generate-image``.

    Payload: ``{"prompt": str, "size"?: str, "n"?: int, "provider"?:
    str, "timeout_seconds"?: int, "user_id"?: str,
    "workspace_id"?: str}``. Returns ``{"status": "ok", "images":
    [{"url"? | "data_b64"?, "mime"}], "provider_used": str}`` or
    ``{"status": "failure", "reason": str}``. Storing results into
    CDN/asset libraries is the caller's job — this function returns raw
    provider output.
    """
    from . import services

    return services.generate_image(
        payload["prompt"],
        size=payload.get("size") or "1024x1024",
        n=int(payload.get("n") or 1),
        provider=payload.get("provider"),
        timeout_seconds=payload.get("timeout_seconds"),
        idempotency_key=payload.get("idempotency_key"),
        **_identity_kwargs(payload),
    )


# ─── Same operations, exposed as TASKS ─────────────────────────────────
#
# Transcription/summary/diarization take minutes, or longer under load — a
# synchronous Function is a bad fit, since the caller must declare a wait
# timeout upfront that the queue has no way to predict. Measured 2026-08-08:
# a 15-minute meeting took 14s to transcribe, 36s to summarize, against a
# 5s default wait — every real recording errored out.
#
# Registered under BOTH primitives deliberately, for the transition:
# deployments still calling `call(...)` keep working, while callers on
# `start(...)` get a queue, observable state, and retries for free. Drop the
# Function registration as a separate decision once nothing calls the sync
# path anymore.
#
# Names match the functions on purpose: one operation, one name, regardless
# of which primitive invokes it.

_LONG_RUNNING = {
    "llm.transcribe": llm_transcribe,
    "llm.summarize": llm_summarize,
    "llm.diarize": llm_diarize,
}


def _register_long_running_as_tasks() -> None:
    from stapel_core.comm import register_task

    for kind, handler in _LONG_RUNNING.items():
        try:
            register_task(kind, handler)
        except ValueError:
            # Already registered (module re-imported) — idempotency, not
            # a config error.
            pass


_register_long_running_as_tasks()
