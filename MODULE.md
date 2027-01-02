# stapel-agent — MODULE.md

Agent-facing map of this module: what it provides, its fork-free extension points, and
anti-patterns. Use it to classify a desired change as **app-layer override via an
extension point** vs **upstream contribution** (see `docs/stdlib-contribution-pipeline.md`
and system-design.md §8.6 in the Stapel monorepo). Stapel modules never import each
other; all cross-module communication goes through `stapel-core` (comm bus, signals,
registries). Everything below is verifiable against the code in this repo.

- Package: `stapel-agent` (PyPI), Python package `stapel_agent`, Django app label `agent`.
- Depends on `stapel-core` only (plus DRF, drf-spectacular; the `anthropic` SDK is optional at runtime).
- Provenance: Python port of a prior NestJS service (design fixed in
  `docs/agent-service-and-core-ts.md` §2). HTTP paths/contracts are kept 1:1 —
  `stapel-translate`'s `AgentProvider` already POSTs to them. The STT/summarize
  surfaces port the legacy recordings service's `recordings/stt/` contract
  (normalized transcript schema, provider router, error taxonomy) behind the
  same facade.

## What this module provides

| Area | Contents |
|---|---|
| Models (`models.py`) | `PromptLog` (immutable per-call ledger: `source` llm_facade/translate/transcribe/summarize/generate_image/other, `model`, `model_size`, `prompt`, `system_prompt`, `response`, `status` success/failure/timeout/error, `error_message`, `input_tokens`/`output_tokens`/`thinking_tokens`/`cache_read_tokens`/`cache_write_tokens`, `duration_ms`, `audio_duration_ms` (billable audio length, distinct from wall clock), `cost_usd`/`cost_basis` (as computed at call time, never recomputed), `user_id`, `workspace_id`, JSON `metadata`, `created_at`; doubles as the cache-by-prompt store) |
| Services (`services.py`) | `complete()` (cache lookup → optional size-ceiling gate → provider → PromptLog row → `{status, result, usage}`; optional `images` for vision), `complete_json()` (JSON-API system prompt + JSON extraction — the `llm.complete` surface), `translate()`, `transcribe()` (STT router walk — see "STT providers"), `summarize()` (single-shot / map-reduce over `complete()`), `generate_image()` (see "Image generation"), `get_provider()` / `get_stt_provider()` / `get_image_provider()` (lazy resolution against the merged registries), `resolve_size_ceiling()` / `enforce_size_ceiling()` / `ModelSizeCeilingExceeded` (see "Model-size ceiling"), `JSON_API_SYSTEM_PROMPT` |
| Metering (`metering.py`) | `scope(context)` / `Meter.summary()` — sums the PromptLog rows one comm Function call wrote into the reply's `metering`, and stamps the request's `context` on each row (`metadata.context`); see "Per-call metering and caller context" below. Django-free |
| Parsing (`parsing.py`) | `parse_json_response()` (direct JSON → fenced block → object anywhere → array anywhere; surrounding prose becomes `comment`), `parse_translation_response()`, Django-free |
| STT seam (`stt/`) | `SttProvider` ABC (incl. the `keyterms`/`provider_options` biasing seam), `AudioRef` (exactly one of url/path/data), `NormalizedTranscript` (incl. the counts-only `biasing` block)/`NormalizedUtterance`/`NormalizedWord` + `transcript_from_dict()`/`utterances_from_words()`, `TranscriptionError` (fatal: the media) / `RetryableTranscriptionError` (this provider cannot serve this request — incl. quota/auth) taxonomy (`stt/base.py`, Django-free) with the shared per-response classifier + `reason` vocabulary (`stt/failures.py`); open registry (`stt/__init__.py`); language router (`stt/router.py`); adapters `whisper-http` / `elevenlabs` / `assemblyai` / `deepgram` / `gladia` / `soniox` / `speechmatics` / `xai-stt` (`stt/providers/`) |
| Summarization prep (`summary.py`) | `render_markdown()` (timestamped `[MM:SS] speaker: text` lines), `build_summary_input()` (token-budget chunking with `seg_NNNN` → start-ms anchors), `split_text_chunks()`, the three system prompts (single-shot / chunk / merge) — Django-free |
| Image seam (`images/`) | `ImageRef` (vision input: exactly one of url/data; wire form url \| base64 `data_b64`), `ImageGenProvider` ABC + `GeneratedImage`, `ImageGenError` (fatal) / `RetryableImageGenError` (transient) taxonomy (`images/base.py`, Django-free); open registry (`images/__init__.py`); built-in `openai-images` adapter (`images/providers/openai_images.py`) |
| HTTP API (`urls.py`, `views.py`) | `api/llm/complete` (accepts optional `images`), `api/llm/translate`, `api/llm/transcribe`, `api/llm/summarize`, `api/llm/generate-image` (all `IsServiceRequest \| IsStaffUser`; hosts mount the app under `agent/`). LLM/STT/image failures are HTTP 200 with `status: "failure"` |
| Providers (`providers/`) | `LlmProvider` ABC + `ProviderResult`/`ProviderError`/`ProviderTimeout` (`providers/base.py`), open registry (`providers/__init__.py`: `BUILTIN_PROVIDERS`, `register_provider()`, `registered_providers()`), `AnthropicProvider` (SDK, default), `OpenAICompatProvider` (any `/chat/completions` dialect), `ClaudeCodeCLIProvider` (opt-in `claude -p` spawn, never the default) |
| Cache (`cache.py`) | `CachePolicy` ABC (`should_cache` / `lookup` / optional `store`) + `PromptLogCachePolicy` default (PromptLog rows + `CACHE_LOOKUP`/`CACHE_TTL`) |
| Privacy & retention (`gdpr.py`, `retention.py`, `management/`) | `AgentGDPRProvider` (section `agent`; registered into `stapel_core.gdpr.gdpr_registry` from `AgentConfig.ready()`, so subject export/erasure reaches the prompt ledger), `purge_prompt_logs()` + `scrub_queryset()` (scrub the text, keep the counters), management command `purge_prompt_logs [--days N] [--dry-run]` — the job a deployment schedules |
| Safety (`safety/`) | `redaction_gate` (provider keys/env secrets never reach a durable artifact), `detect_pwned_markers` / `redact_markers` / `sanitize_for_rag` (prompt-injection flag+escape split), `detect_structured_output_leak` (structured-output scaffolding leaking into a plain answer) |
| System checks (`checks.py`) | `stapel_agent.E001` (DEFAULT_PROVIDER not in the effective registry), `W001` (unimportable provider path), `W002` (entry is not an `LlmProvider` subclass), `W003`/`W004` (the STT equivalents), `W005`/`W006` (the image-registry equivalents), `W018` (a model this deployment is configured to call — completion OR embedding — has no rate card, so its calls store `cost_basis=unpriced`) — registered from `AgentConfig.ready()` |
| Public API (`__init__.py`, PEP 562 lazy) | `__all__ = ["AudioRef", "CachePolicy", "GeneratedImage", "ImageGenProvider", "ImageRef", "LlmProvider", "NormalizedTranscript", "ProviderResult", "SttProvider", "agent_settings", "complete", "generate_image", "register_image_provider", "register_provider", "register_stt_provider", "registered_image_providers", "registered_providers", "registered_stt_providers", "summarize", "transcribe", "translate"]` — Django-free at import |

## Extension points (fork-free)

### Settings — `STAPEL_AGENT` namespace (`conf.py`)

`agent_settings = AppSettings("STAPEL_AGENT", ...)` from `stapel_core.conf`.
Resolution order per key: `settings.STAPEL_AGENT[key]` → flat Django setting of the
same name → environment variable → default. All keys are read **lazily at call time**
(never frozen at import); caches invalidate on `setting_changed`.

| Key | Default | What it customizes |
|---|---|---|
| `MODELS` | `{"small": "claude-haiku-4-5-20251001", "medium": "claude-sonnet-5", "large": "claude-opus-4-8", "xlarge": "claude-fable-5"}` | The size → model map every request goes through. A caller may pass an exact Claude model id from the model table (`claude_models.py`) in place of a size (0.45.0). |
| `PROVIDERS` | `{}` | Overlay **merged over** `providers.BUILTIN_PROVIDERS` — see "LLM providers" below. Resolved lazily per request via `import_string` in `services.get_provider` (not `import_strings` — an unknown/broken entry degrades to `status: "failure"`, never an import-time crash). |
| `DEFAULT_PROVIDER` | `"anthropic"` | Provider used when the request names none. |
| `ANTHROPIC_API_KEY` | `""` | Anthropic SDK key (read lazily per call). |
| `ANTHROPIC_AUTH_TOKEN` | `""` | Claude subscription OAuth token (`sk-ant-oat01-…`): Bearer + `anthropic-beta: oauth-2025-04-20`; wins over the API key. |
| `ANTHROPIC_BASE_URL` | `""` | Anthropic-compatible endpoint (proxy); empty = SDK default. |
| `ANTHROPIC_MODEL_ALIAS_TTL` | `86400` | Seconds a family alias (`haiku`/`sonnet`/`opus` as a model name) stays resolved to the newest `/v1/models` entry of that family; list failure falls back to a built-in id, retried after 10 min. Exact ids pass through. |
| `OPENAI_COMPAT_BASE_URL` / `OPENAI_COMPAT_API_KEY` | `""` | OpenAI-compatible endpoint + bearer token (OpenAI, DeepSeek, MiMo, GLM, Kimi). |
| `OPENAI_COMPAT_MODELS` | `{}` | Per-size model names for openai-compat; missing sizes fall back to `MODELS[size]`. |
| `CLI_BINARY` / `CLI_TIMEOUT` | `"claude"` / `120` | Claude Code CLI binary and the provider timeout (seconds). |
| `MAX_TOKENS` | `4096` | Completion token cap passed to providers. |
| `STT_PROVIDERS` | `{}` | Overlay **merged over** `stt.BUILTIN_STT_PROVIDERS` (whisper-http / elevenlabs / assemblyai / deepgram / gladia / soniox / speechmatics / xai-stt) — same merge semantics as `PROVIDERS`; see "STT providers" below. |
| `DEFAULT_STT_PROVIDER` | `"whisper-http"` | STT provider used when the request pins none and no language route matches. |
| `STT_FALLBACK_CHAIN` | `[]` | Provider names tried in order after the default — on **retryable** failure only (which now includes a provider's quota/billing/auth refusal; only bad media is fatal). |
| `STT_LANGUAGE_ROUTES` | `{}` | `{iso-639-1: [provider names]}` language matrix; beats the default chain, loses to an explicit `provider` in the request. Keys are CANONICALISED before the lookup (0.25.0), so `{"ru": ...}` fires for `ru`/`rus`/`RUS`, and a region is a key of its own (`{"pt-BR": ..., "pt": ...}`). |
| `STT_EXPLICIT_FALLBACKS` | `{}` | `{pinned provider: [fallback names]}` (0.46.0). A request that pins `provider` and is listed here is tried as `[pinned] + its fallbacks`: the same walk and record as a routed call (fallback on a **retryable** failure only; `provider_used`, `fallback_used`, `metadata.attempts`). A pinned provider not listed stays single-name, and `STT_FALLBACK_CHAIN` never applies to a pin. `NO_ENV`: it chooses which adapter serves a pinned call. |
| `STT_LANGUAGE_ALIASES` | `{}` | Extra language codes this deployment's clients or providers use, mapped onto canonical ones (`{"cmn": "zh", "yue": "zh-HK"}`). ISO 639-1 and both ISO 639-2 sets are built in; anything else is **refused** (`UnknownLanguageError`, `reason="language"`) unless it is listed here. `NO_ENV`: an alias picks which adapter a call reaches. |
| `STT_QUOTA_WATCHDOG` | `{"ENABLED": True, "WARN_RATIO": 0.10, "CRITICAL_RATIO": 0.02}` | The provider-balance watchdog (`stt/quota.py`). `ENABLED` gates **both** the scheduled sweep and the alert raised on a live `reason: quota` refusal. Ratios are of the allowance still unspent. `NO_ENV`. |
| `STT_QA` | `{"MAX_GAP_SECONDS": 5.0}` | Transcript QA (`stt/qa.py`). Silence between two consecutive segments longer than this flags `qa.gap` and clears `qa.passed`; `0` disables the check. `NO_ENV`. |
| `STT_TIMEOUT` | `1800` | Hard cap (seconds) on one STT provider's submit+poll cycle. |
| `STT_DOWNLOAD_MAX_BYTES` | `134217728` | Byte cap on an audio URL download (128 MiB). The transfer aborts mid-stream when it is crossed — an oversized body is never buffered whole. |
| `STT_DOWNLOAD_TIMEOUT` | `30.0` | Per-socket connect/read timeout for one hop of that download. |
| `STT_DOWNLOAD_TOTAL_DEADLINE` | `300.0` | Ceiling (seconds) on the **whole** download, redirects included. A per-call `timeout=` may lower it, never raise it — a caller cannot buy a longer hold on a worker than the deployment allows. |
| `STT_DOWNLOAD_ALLOWED_HOSTS` | `[]` | Exact-host allowlist for audio URLs, applied to every redirect hop. A deployment that only ever passes presigned URLs from its own object store lists that store here. **Empty is not a wildcard**: with no allowlist the download is refused unless `STT_DOWNLOAD_ALLOW_ANY_HOST` is on, and `stapel_agent.W015` says so at boot. An SSRF ceiling, so it is in `conf.NO_ENV` — an environment variable is ignored for it and it has to be stated in `settings.py`. |
| `STT_DOWNLOAD_ALLOW_ANY_HOST` | `False` | The explicit opt-out for deployments that genuinely accept audio from arbitrary origins: an empty allowlist then means any **public** host, with the fetcher's https-only / private-IP / redirect guards still applied. Ignored when the allowlist is non-empty. |
| `WHISPER_BASE_URL` / `WHISPER_API_KEY` / `WHISPER_MODEL` | `""` / `""` / `"whisper-1"` | OpenAI-compatible Whisper endpoint (OpenAI API or self-hosted faster-whisper — the key is optional for self-hosted). |
| `ELEVENLABS_API_KEY` / `ELEVENLABS_STT_URL` / `ELEVENLABS_STT_MODEL` | `""` / Scribe URL / `"scribe_v2"` | ElevenLabs Scribe credentials/endpoint/model. |
| `ELEVENLABS_SUBSCRIPTION_URL` | `https://api.elevenlabs.io/v1/user/subscription` | Where the quota watchdog reads `character_count`/`character_limit`. Its own key, not a path derived from the STT URL: a deployment behind a proxy that rewrites one of the two would otherwise poll the wrong origin silently. |
| `ASSEMBLYAI_API_KEY` / `ASSEMBLYAI_BASE_URL` / `ASSEMBLYAI_MODEL` | `""` / `"https://api.assemblyai.com"` / `"universal"` | AssemblyAI credentials/endpoint/`speech_model`. |
| `DEEPGRAM_API_KEY` / `DEEPGRAM_BASE_URL` / `DEEPGRAM_MODEL` | `""` / `"https://api.deepgram.com"` / `"nova-3"` | Deepgram credentials/endpoint/model (synchronous `/v1/listen`). |
| `GLADIA_API_KEY` / `GLADIA_BASE_URL` / `GLADIA_MODEL` | `""` / `"https://api.gladia.io"` / `"solaria-1"` | Gladia credentials/endpoint/model (async upload+create+poll). |
| `SONIOX_API_KEY` / `SONIOX_BASE_URL` / `SONIOX_MODEL` | `""` / `"https://api.soniox.com"` / `"stt-async-v5"` | Soniox credentials/endpoint/model (async; uploads are cleaned up after every run). |
| `SPEECHMATICS_API_KEY` / `SPEECHMATICS_BASE_URL` / `SPEECHMATICS_MODEL` | `""` / `"https://eu1.asr.api.speechmatics.com"` / `"melia-1"` | Speechmatics credentials/region endpoint/model (melia-1 exists in EU1/US1 only). |
| `XAI_API_KEY` / `XAI_STT_URL` | `""` / `"https://api.x.ai/v1/stt"` | xAI STT credentials/endpoint (single synchronous POST; the endpoint has no model parameter). |
| `IMAGE_PROVIDERS` | `{}` | Overlay **merged over** `images.BUILTIN_IMAGE_PROVIDERS` (openai-images) — same merge semantics as `PROVIDERS`; see "Image generation" below. |
| `DEFAULT_IMAGE_PROVIDER` | `"openai-images"` | Image provider used when the request pins none. |
| `IMAGES_BASE_URL` / `IMAGES_API_KEY` | `""` / `""` | OpenAI-compatible `/images/generations` endpoint + key; **both fall back to the `OPENAI_COMPAT_*` pair**, so an OpenAI-flavoured host configures nothing extra. |
| `IMAGES_MODEL` | `""` | Optional model name; empty = omitted from the request (single-model servers). |
| `CACHE_LOOKUP` | `{"llm_facade": False, "translate": True, "summarize": False}` | Per-source cache-by-prompt toggle, honoured by the **default** cache policy (latest `success` row with identical prompt+system_prompt+source **and matching provider + resolved model + model size**; multimodal rows are excluded — the text key can't see pixels). |
| `CACHE_TTL` | `604800` | Cache window in seconds; expired rows are ignored (default policy). |
| `CACHE_ALLOW_UNSCOPED` | `[]` | Sources whose content the host declares **non-personal**, so a call without `user_id` may still use the shared cache. Empty = fail closed: an unscoped call skips the cache rather than risk answering one tenant with another's response. |
| `PROMPT_LOG_RETENTION_DAYS` | `90` | Age after which `purge_prompt_logs` scrubs a ledger row's TEXT (prompt, system prompt, response, error); the row and its token counters stay for accounting. `None` = keep text forever, an explicit decision the host owns. |
| `PROMPT_LOG_RETENTION_SCHEDULED` | `False` | The host declares that its scheduler (cron, systemd timer, CronJob) runs `manage.py purge_prompt_logs`. Left false, `stapel_agent.W014` warns at boot that the retention window is a number nothing enforces. A Celery beat entry running the job is detected and needs no declaration. |
| `MODEL_SIZE_CEILING_ENTITLEMENT` | `None` | Entitlement key in STAPEL_BILLING's plan catalog that caps how far up `MODELS`' size ladder a caller's plan reaches. `None` (the default): the seam is CLOSED — `complete()` never asks billing anything, byte-identical to every release before 0.13. Set it to a key name (e.g. `"llm.model_size_ceiling"`) to turn it on. See "Model-size ceiling" below. |
| `CACHE_POLICY` | `"stapel_agent.cache.PromptLogCachePolicy"` | Dotted path to a `CachePolicy` subclass — in `import_strings`, instantiated per call. See "Cache policy" below. |

### LLM providers — open registry with MERGE semantics (flagship seam)

Unlike billing's `PAYMENT_PROVIDER` (a single replace-style dotted path), the
provider registry is **additive**. Three layers, later wins per name:

1. `providers.BUILTIN_PROVIDERS` (anthropic / openai-compat / claude-code);
2. `STAPEL_AGENT["PROVIDERS"]` — merged **over** the built-ins: adding one custom
   provider never requires restating the built-ins; setting a name to `None`/`""`
   removes it from the effective registry;
3. runtime registrations via `stapel_agent.register_provider(name, cls_or_path)` —
   for app-layer packages registering from their own `AppConfig.ready()`.

`registered_providers()` returns the effective mapping; `services.get_provider(name)`
resolves against it lazily per request.

```python
# myproject/llm.py
from stapel_agent import LlmProvider, ProviderResult

class AcmeProvider(LlmProvider):
    name = "acme"
    def complete(self, *, prompt, model, system_prompt=None):
        ...
        return ProviderResult(text=..., input_tokens=..., output_tokens=...)

# settings.py — one entry, built-ins untouched; None removes a name
STAPEL_AGENT = {
    "PROVIDERS": {"acme": "myproject.llm.AcmeProvider", "claude-code": None},
    "DEFAULT_PROVIDER": "acme",
}

# — or at runtime, from an AppConfig.ready():
from stapel_agent import register_provider
register_provider("acme", AcmeProvider)   # class or dotted path
```

Misconfiguration is caught at startup by the system checks (`stapel_agent.E001`
for a `DEFAULT_PROVIDER` missing from the effective registry; `W001`/`W002` for
unimportable or non-`LlmProvider` entries — warnings, because unused broken
entries must not block deploys while lazy resolution degrades them to
`status: "failure"` per request).

ABC contract:

| Member | Signature | Contract |
|---|---|---|
| `complete` | `(*, prompt: str, model: str, system_prompt: str \| None = None, images: list[ImageRef] \| None = None) -> ProviderResult` | Return the completion; raise `ProviderError` on failure, `ProviderTimeout` on timeout (logged as status `timeout`). Fill every token field you can — the ledger is the point. |
| `resolve_model` | `(model_size: str, default: str) -> str` | Optional override: map a size to this backend's model name; *default* is the already-resolved `MODELS[model_size]` (see `OpenAICompatProvider`). |
| `supports_images` | class attribute, default `False` | Set `True` **and** accept the `images` kwarg to opt into vision. The service passes `images` only when non-empty and only to providers with the flag — pre-vision subclasses with the old three-argument signature keep working, and unsupporting providers degrade to a clear `status: "failure"`. |

Providers must read credentials lazily (at call time, via `agent_settings`), never at
import — and never crash the process for a missing optional dependency (raise
`ProviderError` with a clear message instead; see `AnthropicProvider`).

### Vision input — `images` on `llm.complete`

`ImageRef` (`images/base.py`, Django-free) carries exactly one of `url` /
`data` (bytes; `mime` defaults to `image/png`). Over comm/HTTP only `url` or
base64 `data_b64` travel — the JSON schema and the request serializer reject
raw-bytes keys and invalid base64; `ImageRef(data=...)` exists for in-process
callers. Provider mapping:

- `AnthropicProvider` → content blocks `{"type": "image", "source":
  {"type": "url"|"base64", ...}}` followed by the text block;
- `OpenAICompatProvider` → `content: [{"type": "image_url", "image_url":
  {"url": <url-or-data-URI>}}, ..., {"type": "text", ...}]`;
- `ClaudeCodeCLIProvider` → no vision (`supports_images = False`): an image
  request through it fails fast with `status: "failure"`.

Cache interaction: the prompt cache is **text-keyed**, so image requests
bypass lookup and store, and the default policy's `lookup()` excludes
multimodal ledger rows — identical text over different pixels never collides
in either direction. The ledger row records `metadata.images = {count,
kinds}` — never bytes.

**Image size limits are not enforced in this module (by design).** A
too-large image is not rejected locally — it is sent to the vendor, which
returns its own 4xx, mapped to a clean `status: "failure"` (no crash, no
bytes in the ledger). The trade-off: the error is vendor-worded, not
localized, and the upstream bandwidth is spent. For HTTP callers the
effective ceiling is Django's `DATA_UPLOAD_MAX_MEMORY_SIZE` (2.5 MB
default); comm and in-process `ImageRef(data=...)` callers have no cap. A
host that wants a hard local limit should gate before calling — e.g. a
provider subclass that checks each ref's byte size against the vendor's
documented maximum and raises `ProviderError`.

### STT providers — a second open registry, same merge semantics

`stt/__init__.py` mirrors the LLM registry exactly. Three layers, later wins
per name:

1. `stt.BUILTIN_STT_PROVIDERS` (`whisper-http` / `elevenlabs` / `assemblyai` /
   `deepgram` / `gladia` / `soniox` / `speechmatics` / `xai-stt`);
2. `STAPEL_AGENT["STT_PROVIDERS"]` — merged **over** the built-ins (add one
   name, never restate the rest; `None`/`""` removes a name);
3. runtime `stapel_agent.register_stt_provider(name, cls_or_path)` — highest
   precedence, for app-layer `AppConfig.ready()`.

`registered_stt_providers()` returns the effective mapping;
`services.get_stt_provider(name)` resolves lazily per request.

**Routing** (`stt/router.py`, `select_chain()`): explicit `provider` in the
request → single-name chain, **no fallback** (a pinned provider's failures must
stay visible; since 0.46.0 unless `STT_EXPLICIT_FALLBACKS` lists fallbacks for that provider, then `[provider] + those`) → `STT_LANGUAGE_ROUTES[lang]` (the language CANONICALISED — `eng` → `en`,
`pt_br` → `pt-BR` — and tried most-specific first, so `pt-BR` beats `pt`)
→ `[DEFAULT_STT_PROVIDER] + STT_FALLBACK_CHAIN`. The service walks the chain on
`RetryableTranscriptionError`, and **`stt/failures.py` is the single place that
decides what that is** — per provider RESPONSE, never per status class. Only
the media itself is fatal (`400`/`413`/`415`/`422` about the audio, a job the
provider ran and failed), because only the media fails identically on the next
provider. Every account condition walks: quota/billing (`402`, or a `401`/`403`/
`429`/`400` whose body says quota, credits, billing, subscription), a refused or
missing key, a throttle, a `5xx`, a timeout, a transport error, a capability gap
(a language pack this provider does not have). Each attempt carries a `reason` —
`quota` / `auth` / `rate` / `server` / `unavailable` / `unsupported` / `timeout` /
`transport` / `media` / `job` — and when the whole chain is exhausted the returned
`reason` names every provider and why it declined. Every `transcribe()` call
writes one PromptLog row: `source=transcribe`, `model` = provider name, LLM token
columns NULL, `metadata.attempts` = the per-provider walk
(`{provider, error_kind, reason, error}` per entry). A successful call also
stores the billable quantity — `audio_duration_ms` from the provider's own
reported duration, and `cost_usd`/`cost_basis` from the STT rate card for that
provider (its model config when the catalog has one, so price variants and
hybrid diarization stages are included; the bare card otherwise, which is how
a host-registered adapter gets priced). A provider that reports no duration,
or one with no rate card, leaves the row `unpriced` and says so in the log —
unknown, never free.

`unpriced` is honest, and honest is not the same as visible. The warning is one
line per call, in a worker, identical every time: a client fleet ran a whole
composer feature that way and metering could not cost it at all. So the rate
card is also checked against the configuration, not just against itself —
`stapel_agent.W018` resolves the models this deployment will actually call
(through the provider's own `resolve_model`, so an `OPENAI_COMPAT_MODELS`
overlay is what gets checked, not the ladder underneath it) and names any that
`pricing.PRICES_USD_PER_MTOK` has never heard of, at `manage.py check` time,
before the first call. A test that guards the shipped ladder is green about the
wrong models the moment a deployment overrides them.

It covers **both billable surfaces**, because a check that watched only
completions was green about half the spend: the configured `EMBEDDINGS_MODEL`
is resolved against `pricing.EMBEDDING_PRICES_USD_PER_MTOK` merged under
`STAPEL_AGENT["EMBEDDING_PRICES"]`, and reported in the same finding.

### Embeddings are metered too

An `embed()` row carries `input_tokens` (from the provider's own reported
`usage`; embeddings have no output tokens, so `output_tokens` is 0) and
`cost_usd`/`cost_basis` from the embeddings rate card. `model` holds the MODEL
the provider reported — the provider name lives in `metadata["provider"]` and
is the fallback only when a self-hosted server reports no model at all. Until
0.20.0 that column held the provider name and the row carried no counts and no
cost, so a whole surface sat outside metering and no card keyed by model could
ever have matched it.

Two ways to be unpriced, and they are one finding from opposite ends: nothing
prices the model, or the provider reported no billable quantity. Either leaves
`cost_usd` NULL — not `0.0` — so a SUM cannot absorb an unknown as if it were
nothing. **A declared `0.0` is the opposite of that**: a host that runs its own
embedder is not billed per query, and `STAPEL_AGENT["EMBEDDING_PRICES"] =
{"<model>": 0.0}` says so, landing the row at `0.00` with
`cost_basis=pricing_estimate`. Free and unknown are different rows. The shipped
table carries no zero entries on purpose — a library asserting a price about
somebody else's endpoint is the same fabrication as guessing a published one.

ABC contract (`stt/base.py`, Django-free):

| Member | Signature | Contract |
|---|---|---|
| `transcribe` | `(*, audio: AudioRef, language: str \| None = None, diarization: bool = False, timeout_seconds: int \| None = None, keyterms: list[str] \| None = None, provider_options: dict \| None = None) -> NormalizedTranscript` | Synchronous (polling-based) batch transcription. Classify a provider answer through `stt.failures` (`raise_for_status` / `missing_credentials` / `unsupported` / `timed_out` / `transport` / `unavailable` / `job_failed`) instead of hand-rolling the taxonomy: `TranscriptionError` is for the media alone, everything else is `RetryableTranscriptionError` so the chain walks. `keyterms` = the generic vocabulary-biasing seam (see below); `provider_options` = free-form per-provider passthrough applied AFTER the adapter's own request params — never silently dropped. |
| `name` / `supports_diarization` / `supports_keyterms` / `supported_languages` / `cost_per_hour` | class attributes | Stable id (stored on the PromptLog row), capability flags, optional USD/hour for billing hosts. |
| `speech_model` | class attribute (`str \| None`, default None) | **Per-registration model pin** — the STT mirror of fixing a model on an LLM registration. Set it on a subclass to force one engine/model for that registered name, overriding the provider's configured default (`WHISPER_MODEL` / `ELEVENLABS_STT_MODEL` / `ASSEMBLYAI_MODEL`); None falls back to that default. `effective_model()` returns the pin-or-default and `default_speech_model()` the configured default (providers override it to read their setting). Two registrations of one adapter class can thus carry different models without a settings change or a fork. |
| `quota_status` | `(*, timeout_seconds: int \| None = None) -> ProviderQuota \| None` | **Optional** (0.25.0). What is left on the account, for the quota watchdog (`stt/quota.py`). The base returns `None` and most adapters keep it: few STT APIs expose a balance, and a watchdog that invented a number for them would be worse than one that says nothing. `None` means *unknown*, never *empty*. ElevenLabs implements it against `GET /v1/user/subscription`. Must never raise — one unreachable endpoint may not end the sweep over the others. |

**Vocabulary biasing** (`keyterms`): a normalized list of plain terms (no
provider weight syntax). Adapters with `supports_keyterms = True` map it onto
their provider's own parameter — Deepgram Nova-3 repeated `keyterm` query
params (~500-token budget), ElevenLabs Scribe `keyterms` (<50 chars / ≤5
words / ≤1000 terms; +20% billing surcharge), AssemblyAI `keyterms_prompt`
(≤6 words per phrase, ≤1000 words total), xAI repeated `keyterm` multipart
fields (≤100 × 50 chars). Per-provider limits TRUNCATE (never error);
adapters without support report the request instead of failing. Application
metadata comes back generically as `NormalizedTranscript.biasing =
{"applied": bool, "terms_sent": int, "terms_truncated": int} | None` —
**counts only, never the terms**: term lists are customer data and stay out
of transcripts, ledgers and logs. Dictionary storage/selection, routing
matrices and biasing telemetry are app-layer concerns, not core's.

`AudioRef` carries exactly one of `url` / `path` / `data` (+ optional `mime`).
Cloud adapters that need a fetchable URL call `audio.require_url(provider=...)`
(fatal error otherwise); upload-style adapters call `audio.read_bytes(...)`,
which accepts any ref kind. `audio.describe()` is the PII-safe form logged to
the ledger (URL host only — no signed query strings, no raw bytes).

The URL in an `AudioRef` arrives in the request payload, so `read_bytes()` is
an SSRF and a memory sink and does not fetch it itself: it goes through
`stapel_core.net.fetch_bytes`, the fleet's one guarded fetcher — https only,
every resolved address checked against private/loopback/link-local/CGNAT and
cloud-metadata ranges, the socket pinned to the validated IP (DNS rebinding
buys nothing), every redirect re-validated from scratch, the body capped
mid-stream and the whole operation bounded by a deadline. The four
`STT_DOWNLOAD_*` settings above are its ceilings. A refusal is a fatal
`TranscriptionError`, never a retryable one — the next provider in the chain
would be handed the same bad ref.

Worked example — a self-hosted **GigaAM** endpoint (a ru-quality STT engine)
stays app-layer; no fork:

```python
# myproject/stt.py
import requests
from stapel_agent import AudioRef, SttProvider
from stapel_agent.stt.base import (
    NormalizedTranscript, RetryableTranscriptionError, TranscriptionError,
    utterances_from_words,
)

class GigaAmProvider(SttProvider):
    name = "gigaam"
    supported_languages = frozenset({"ru"})

    def transcribe(self, *, audio, language=None, diarization=False,
                   timeout_seconds=None):
        payload = audio.read_bytes(provider=self.name)   # any ref kind
        # `timeout_seconds is None` → default; never `or <default>` — an
        # explicit 0 must stay 0 (the request boundary rejects non-positive
        # values with `minimum: 1`, so 0/negatives never reach here).
        timeout = 1800 if timeout_seconds is None else timeout_seconds
        resp = requests.post("http://gigaam:8080/transcribe",
                             files={"file": payload}, timeout=timeout)
        if resp.status_code == 429 or resp.status_code >= 500:
            raise RetryableTranscriptionError(f"gigaam {resp.status_code}",
                                              provider=self.name)
        if resp.status_code >= 400:
            raise TranscriptionError(f"gigaam {resp.status_code}", provider=self.name)
        body = resp.json()
        words = [...]  # map body["words"] → NormalizedWord(text, start, end)
        return NormalizedTranscript(
            provider=self.name, language="ru",
            duration_seconds=body.get("duration"),
            words=words, utterances=utterances_from_words(words), raw=body,
        )

# settings.py — route Russian audio to it, everything else stays default
STAPEL_AGENT = {
    "STT_PROVIDERS": {"gigaam": "myproject.stt.GigaAmProvider"},
    "STT_LANGUAGE_ROUTES": {"ru": ["gigaam", "whisper-http"]},
}

# — or at runtime, from an AppConfig.ready():
from stapel_agent import register_stt_provider
register_stt_provider("gigaam", GigaAmProvider)
```

Misconfiguration is caught at startup by `stapel_agent.W003` (unimportable /
non-`SttProvider` `STT_PROVIDERS` entry) and `W004` (`DEFAULT_STT_PROVIDER`,
`STT_FALLBACK_CHAIN`, `STT_LANGUAGE_ROUTES` or `STT_EXPLICIT_FALLBACKS` (0.46.0: a
key or value that is not a registered name, or a value that is not a list) referencing a name missing from
the effective registry). All STT checks are warnings — STT is an optional
surface and a broken entry degrades to `status: "failure"` per request.

### STT model configs + rate cards — two more open registries

A provider name does not identify a run, and therefore cannot price one.
Deepgram bills $0.258/hr monolingual and $0.312/hr multilingual over the *same*
wire model `nova-3`; AssemblyAI is $0.17/hr on Universal-2 and $0.23/hr on
Universal-3.5 Pro. `stt/model_configs.py` names those combinations:

```python
from stapel_agent.stt.model_configs import (
    ModelConfig, estimate_cost, get_config, hourly_rate,
    register_stt_model_config, resolve_config,
)

hourly_rate(get_config("deepgram_nova3_multi"))        # 0.312
estimate_cost(get_config("deepgram_nova3_multi"), 5000)  # USD for 5 s
resolve_config("deepgram", "multi").model_config_id    # attribute a legacy
                                                       # provider-only run
```

A `ModelConfig` carries `provider_id` (the **STT registry key**, so config,
adapter and rate card share one name), `model_id`, the `provider_params` the
adapter really sends, `adapter_kwargs` (the per-registration pin — the
`speech_model` class attribute of the adapter subclass a host registers, which
is how two configs of one provider differ by *model*), `pricing_kwargs` (the
price-variant channel for configs that share a wire model but bill
differently), an optional `diarization` stage spec (hybrid: STT text + an
external diarization provider's speakers), and `warnings` — provider-contract
facts, not quality opinions.

"The params the adapter really sends" is a checked claim, not a comment:
`tests/test_stt_registry_conformance.py` drives every shipped config's own
adapter — pinned through its `adapter_kwargs`, resolved through the provider
registry — against a stub transport and compares `provider_params` with the
parameters that actually reached the request, in both directions. A catalog
entry that advertises a knob no adapter sends fails the build. What that gate
cannot see is what the *provider* does with the request: only a live call
proves that `filler_words=true` really preserves fillers.

It carries **no price field**. `hourly_rate()` / `estimate_cost()` ask the
provider's rate-card module, so the card and the estimate are one computation
and cannot drift apart. Which module prices which provider is the second
registry, same merge semantics:

1. `stt.pricing.BUILTIN_STT_PRICING_MODULES` (the seven priced providers;
   `whisper-http` is deliberately absent — a self-hosted endpoint has no
   published card, and a $0 stub would report someone's GPU bill as free);
2. `STAPEL_AGENT["STT_PRICING_MODULES"]` — `{provider name: dotted path}`;
3. runtime `register_stt_pricing_module(name, module_or_path)`.

`pricing_module(provider)` returns the module or `None` — never a zero. A rate
card is duck-typed (`estimate_cost(duration_ms, *, model=..., **kwargs) ->
float | None`), so a host points at its own `pricing.py` rather than
subclassing, and a negotiated rate is a registered module rather than numbers
edited into config objects.

The catalog itself merges the same way (`BUILTIN_STT_MODEL_CONFIGS` ←
`STAPEL_AGENT["STT_MODEL_CONFIGS"]` ← `register_stt_model_config(config)`):

```python
# AppConfig.ready() — the Growth tier we actually signed, priced not copied
register_stt_model_config(ModelConfig(
    model_config_id="house_dg_growth", display_name="Deepgram Nova-3 (Growth)",
    provider_id="deepgram", model_id="nova-3", default_language="en",
    pricing_kwargs={"tier": "growth"},
))
```

Not here, on purpose: **measured quality**. The research harness this came from
carries per-config WER measured on a referenced corpus; a framework has no
corpus, and a quality number without one is a rumour. For the same reason
`get_default_config(provider_id)` requires a provider — ranking configs across
providers needs a measurement. Language and capability questions are answered
by `SttProvider.supported_languages` / `supports_diarization`, from the adapter
that has to honour them.

> `SttProvider.cost_per_hour` is an older, coarser answer to the same question —
> a hand-written per-provider ballpark surfaced by `llm.stt_catalog`. Where the
> two disagree the rate-card module is the one with a dated source line.

### Image generation — a third open registry, same merge semantics

`images/__init__.py` is the third instance of the house registry pattern:

1. `images.BUILTIN_IMAGE_PROVIDERS` (`openai-images` — the OpenAI images
   dialect `POST {base}/images/generations`: OpenAI, Together, self-hosted
   compatibles);
2. `STAPEL_AGENT["IMAGE_PROVIDERS"]` — merged **over** the built-ins
   (`None`/`""` removes a name);
3. runtime `stapel_agent.register_image_provider(name, cls_or_path)` —
   highest precedence, for app-layer `AppConfig.ready()`.

ABC contract (`images/base.py`, Django-free):

| Member | Signature | Contract |
|---|---|---|
| `generate` | `(*, prompt: str, size: str = "1024x1024", n: int = 1, timeout_seconds: int \| None = None) -> list[GeneratedImage]` | Raise `RetryableImageGenError` on transient failure (network, 429, 5xx, timeout), `ImageGenError` on permanent failure (bad prompt/size, auth). |
| `name` / `supported_sizes` | class attributes | Stable id (stored on the PromptLog row); set of `"WxH"` strings or None for "any" — the service rejects unsupported sizes before calling out. |

Vendors with their own protocols (Stability, Ideogram, ...) stay app-layer:

```python
# myproject/imagegen.py
from stapel_agent import GeneratedImage, ImageGenProvider

class StabilityProvider(ImageGenProvider):
    name = "stability"
    supported_sizes = frozenset({"1024x1024", "1152x896"})

    def generate(self, *, prompt, size="1024x1024", n=1, timeout_seconds=None):
        ...  # call the Stability REST API; raise Retryable/ImageGenError
        return [GeneratedImage(mime="image/png", data_b64=...)]

# settings.py — one entry, openai-images stays available
STAPEL_AGENT = {"IMAGE_PROVIDERS": {"stability": "myproject.imagegen.StabilityProvider"}}
# — or: register_image_provider("stability", StabilityProvider) in ready()
```

Misconfiguration is caught by `stapel_agent.W005` (unimportable /
non-`ImageGenProvider` entry) and `W006` (unknown `DEFAULT_IMAGE_PROVIDER`)
— warnings, same rationale as the STT checks.

**Module boundary — storage is the CALLER's job.** `generate_image()` returns
the provider's raw results (`url` and/or `data_b64` per image) and writes the
ledger row, nothing else. Placing images into stapel-cdn / asset libraries,
metering, and placement belong to the system-design §8.8 gateway verb in the
calling tier — this module never talks to storage. The ledger row is
`source=generate_image`, `model` = provider name, prompt logged, response
**not** logged raw (`metadata.images = {count, mimes, bytes_total}` instead),
token columns NULL.

### Summarization contract

`services.summarize(text_or_transcript, *, language=None, model_size="medium",
provider=None, user_id=None, workspace_id=None, chunk_tokens=None,
idempotency_key=None, purpose_guidance=None, purpose_label=None)` accepts a `str`, a
`NormalizedTranscript`, or its `to_dict()` form (the shape `llm.transcribe`
returns) — exactly one input, enforced at every surface. Transcripts are
rendered to timestamped `[MM:SS] speaker: text` Markdown; `summary.py` chunks
by token budget (`DEFAULT_CHUNK_TOKENS` = 15 000, ≈4 chars/token) with
`seg_NNNN` → start-ms anchors for click-to-timestamp UIs. One chunk →
single-shot; more → map-reduce (per-chunk summaries, then a merge pass), all
through `services.complete()` — so every pass lands in the ledger as
`source=summarize` with full token accounting, and `usage` in the response is
the aggregate across all passes. Cache-by-prompt is off for `summarize` by
default (`CACHE_LOOKUP`).

**Recording type (purpose).** The optional pair `purpose_label` (≤64 chars,
`summary.PURPOSE_LABEL_MAX_CHARS`) and `purpose_guidance` (≤2000,
`PURPOSE_GUIDANCE_MAX_CHARS`) adds the uploader's recording type to the system
prompts. Both or nothing: a label without guidance (or the reverse, or a blank
one) changes nothing, and the prompts stay byte-identical. With both:

- single shot and merge: base + `"\n\n## Recording type\nRecording type
  (uploader's choice): <label>\n<guidance>\n"` + language suffix
  (`summary.purpose_block`);
- each chunk: base + `"\n\nRecording type (uploader's choice): <label>\n"`
  + language suffix (`summary.purpose_label_line`) — guidance asks for an
  overview and lists, which collide with "THIS PART only".

The block ends with a newline, so `" Respond in <language>."` stays the last
line. Over-length values are schema errors on `llm.summarize` and an `input`
failure from `services.summarize`. The idempotency key is the caller's: put a
digest of the purpose texts in it, so a part checkpointed under one purpose is
never served under another.

### Cache policy (dotted-path swap)

`STAPEL_AGENT["CACHE_POLICY"]` points at a `stapel_agent.cache.CachePolicy`
subclass (instantiated per call). The default `PromptLogCachePolicy` implements the
stock behaviour: `should_cache(source)` reads `CACHE_LOOKUP`, `lookup()` returns the
latest successful `PromptLog` response with identical
prompt+system_prompt+source **and the same provider + resolved model + model
size** within `CACHE_TTL`. Swap it for Redis or a no-op without forking:

| Method | Signature | Contract |
|---|---|---|
| `should_cache` | `(source: str) -> bool` | Whether this source consults the cache at all. |
| `lookup` | `(prompt, system_prompt, source, *, provider, model, model_size, user_id=None) -> str \| None` | Cached raw response text, or None on a miss. `provider`/`model` (resolved `MODELS[model_size]`)/`model_size` are part of the key — a "small" answer must never satisfy a "large" request, an explicit `provider=` must not collide with the default, and a model-version bump in `MODELS` must invalidate old rows. `user_id` is the caller's scope and is part of the key too: two tenants sending the same words are not entitled to each other's answers. |
| `store` | `(prompt, system_prompt, source, response, *, provider, model, model_size, user_id=None) -> None` | Optional (no-op default): persist a success for policies with external storage — the default policy needs nothing here because the PromptLog ledger row IS its storage. |

> **Breaking in 0.2.0:** `lookup`/`store` gained the keyword-only
> `provider`/`model`/`model_size` params. A custom policy must add them to
> its overrides (they are required, not defaulted — a mismatch is a loud
> `TypeError`, never a silent cross-model cache hit). See CHANGELOG.

A cache entry belongs to whoever asked for it. `services` passes the call's
`user_id` to the policy, the default policy filters ledger rows on it, and a
call that carries **no** scope does not touch the cache at all unless its
source is listed in `CACHE_ALLOW_UNSCOPED`. A policy whose `lookup` signature
predates `user_id` cannot tell two tenants apart, so it is not asked to: the
caller logs a warning and skips the cache rather than hand a stranger's answer
back.

The `PromptLog` ledger row is written for every provider call **regardless of the
policy** — caching is a read seam; token accounting is not optional.

### Model-size ceiling (optional, closed by default)

`STAPEL_AGENT["MODEL_SIZE_CEILING_ENTITLEMENT"]` names an entitlement key in
STAPEL_BILLING's plan catalog. Unset (`None`, the default), `complete()` never
asks billing anything — every call resolves and completes exactly as it did
before this key existed. Configured, `complete()` consults
`services.resolve_size_ceiling(user_id, workspace_id)` before running the
call and refuses a request whose `model_size` sits above what the caller's
plan resolves to.

| Symbol | Signature | Contract |
|---|---|---|
| `resolve_size_ceiling` | `(user_id, workspace_id=None) -> str \| None` | The largest `MODEL_SIZES` entry `user_id`'s plan entitles them to, or `None` for "no ceiling". Also exported from the package root (`stapel_agent.resolve_size_ceiling`) so a caller (Studio's architect) can clamp an escalation **before** it happens instead of hitting the refusal. |
| `enforce_size_ceiling` | `(model_size, user_id, workspace_id=None) -> None` | Raises `ModelSizeCeilingExceeded` if `model_size` is above the resolved ceiling; a no-op otherwise (including when the seam is closed). |
| `ModelSizeCeilingExceeded` | `Exception` with `.requested_size` / `.ceiling` | Raised only inside `services`; `complete()` catches it immediately and degrades to the house `{"status": "failure", ...}` contract — never raised across the public API. |

Billed via `stapel_core.comm.call("billing.check_entitlement", {"user_id",
"key", "quantity": 1})`, reading `{"allowed", "limit", "reason"}` back
(`limit` is a 1-based rank into `MODEL_SIZES`). **No ceiling is applied**
(fails OPEN, logged) in every one of these cases — mirroring
a client backend's `recordings_ext.entitlement` gate exactly:

- the switch is unset;
- the call carries no `user_id` (nothing to ask billing ABOUT — logged as a
  warning, since a system-internal call has no plan);
- `billing.check_entitlement` is unreachable (`CommError` — not installed, no
  route, network failure — logged as a warning: refusing an otherwise-
  permitted size because OUR OWN billing call failed is worse than the cost
  of one over-generous call);
- billing answered but with nothing usable to cap TO — a bool-only
  entitlement or a denial from an unknown key/plan (logged as an ERROR: this
  one means the deployment's plan catalog needs fixing).

A refusal is a normal `{"status": "failure", "reason":
REASON_MODEL_SIZE_CEILING, "ceiling": ..., "requested_size": ...}` envelope
(threaded through `complete_json`/`summarize` too) — an upsell surface, never
a silent downgrade to a smaller size. `workspace_id` is accepted at every call
site for signature symmetry but not consulted:
`billing.check_entitlement` is user-anchored only, and this package has no
mapping from an opaque `workspace_id` to a billing subject.

### Swappable models

None. `PromptLog` has a fixed `db_table` (`agent_prompt_log`) and no user FK — it
stores `user_id` as an opaque string, so it works with any (or no) user model. Extend
per-call data via `metadata` (JSON) or an app-layer model keyed by `PromptLog.id` —
do not fork to add columns.

### Serializer seams (`views.py`)

All views mix in `SerializerSeamMixin` (`request_serializer_class` /
`response_serializer_class` + overridable getters); subclass the view, swap the
serializer, remount the URL — HTTP method bodies stay untouched.

| View | Route (name) | Request serializer | Response serializer |
|---|---|---|---|
| `LlmCompleteView` | `api/llm/complete` (`llm-complete`) | `CompleteRequestSerializer` (validates `images` entries: exactly one of url/data_b64, base64 must decode) | — (plain contract dict, see below) |
| `LlmTranslateView` | `api/llm/translate` (`llm-translate`) | `TranslateRequestSerializer` (maps wire key `"from"` → `from_lang`) | `TranslateResponseSerializer` (`TranslateResponse` dataclass; None keys dropped after serialization — absent keys stay absent on the wire) |
| `LlmTranscribeView` | `api/llm/transcribe` (`llm-transcribe`) | `TranscribeRequestSerializer` | — (plain contract dict, see below) |
| `LlmSummarizeView` | `api/llm/summarize` (`llm-summarize`) | `SummarizeRequestSerializer` (400 on not-exactly-one of text/transcript, 400 on a bad model size) | `SummarizeResponseSerializer` (`SummarizeResponse` dataclass; None keys dropped) |
| `LlmGenerateImageView` | `api/llm/generate-image` (`llm-generate-image`) | `GenerateImageRequestSerializer` (400 on `n` outside 1-10 or `timeout_seconds` < 1) | — (plain contract dict, see below) |

`LlmCompleteView`, `LlmTranscribeView` and `LlmGenerateImageView` deliberately
have **no response serializer**: complete's `result` is arbitrary JSON — an
object or an array, whatever structure the prompt asked the model for —
transcribe's `transcript` embeds the raw provider payload under `raw`, and
generate-image's entries carry `url` or `data_b64` depending on the backend;
a typed dataclass serializer cannot express any of these without lying about
the schema. The plain `{status, ...}` dict is the contract there; the
translate and summarize responses ARE typed, so they get the full seam.

### Events & functions (comm surface)

Transport-agnostic via `stapel_core.comm` (in-process in a monolith, NATS/HTTP in
microservices — same code). JSON Schemas live in `schemas/functions/`.

**Emits** (schemas in `schemas/emits/`):

| Action | Payload | When |
|---|---|---|
| `gdpr.section.erased` | `owner: "agent"`, `subject_type`, `subject_key`, `correlation_id`, `receipt_id`, `counts: {prompt_logs}` | This module finished erasing one subject — see "Erasure" below. Emitted inside the erasure's transaction |
| `gdpr.owner.alive` | `owner: "agent"`, `subject_types`, `correlation_id` | Answer to `gdpr.owner.probe`, from the same subscriber that erases |

**Consumes** (schemas in `schemas/consumes/`). The erasure protocol is not
written here: `AgentConfig.ready()` calls
`stapel_core.gdpr.register_gdpr_owner("agent", SUBJECT_TYPES, erase_subject)`
and core supplies the three handlers, with the deterministic receipt id and
the receipt inside the erase's transaction. Registering by name is also what
stands core's provider bridge down for this section exactly rather than for
the whole app (`gdpr.W012`):

| Action | Handler | What it does |
|---|---|---|
| `gdpr.erasure.requested` | core, via `register_gdpr_owner` | Erases the named subject from the `PromptLog` rows — content scrubbed, ids pseudonymized, ledger kept — and receipts with counts. Subject types not claimed are ignored |
| `gdpr.owner.probe` | core, via `register_gdpr_owner` | Answers `gdpr.owner.alive`, from the same module as the erasure |
| `user.deleted` | core, via `register_gdpr_owner` | DEPRECATED account signal (stapel-gdpr drops it in its 0.6.0); routed through the same erase call |
| `user.merged` | `actions.handle_user_merged` | The other half of an account's life cycle (stapel-auth 0.30.0). **Merge policy: re-point, keep everything** — `PromptLog.user_id` moves from `from_user_id` to `into_user_id`; content, tokens, cost and `workspace_id` are untouched, because a prompt log row is metering the deployment already paid for and a merge joins two people, not two tenants. Idempotent (a redelivery re-points 0 rows). Answering only `user.deleted` is `stapel_core.lifecycle.E001` |

**Functions provided** (`functions.py`, registered in `AgentConfig.ready()`):

| Function | Payload | Returns |
|---|---|---|
| `llm.complete` | `{prompt \| user_content_blocks, model: "small"\|"medium"\|"large"\|"xlarge" or an exact Claude id from the model table (`claude_models.py`, 0.45.0), system_prompt?, provider?, images?: [{url} \| {data_b64, mime?}], max_tokens?, schema?, thinking?: "disabled"\|"adaptive"\|"between_tools", effort?: "low"\|"medium"\|"high"\|"xhigh"\|"max"}` — image entries are url or base64 only (schema-enforced oneOf; a raw `data` key is rejected). 0.45.0: `effort` goes on the wire as `output_config.effort`; `disabled` is sent as the value that model takes to turn thinking off (`between_tools` on claude-sonnet-5-5); a combination the model answers with 400 is refused before the call, and a declined request ends as reason `refusal` | Same dict as the HTTP response: `{status, result?, comment?, reason?, usage?}` |
| `llm.translate` | `{from_lang, to, entries: {key: text}}` (comm uses `from_lang`, not the HTTP wire key `from`) | `{status, result?: {key: translated}, reason?}` |
| `llm.transcribe` | `{audio_url, language?, diarization?, provider?, timeout_seconds? (>= 1)}` — **URLs only, never raw audio bytes** (`additionalProperties: false` rejects `data`/`path` keys); byte/path refs exist only for in-process `services.transcribe(AudioRef(...))` callers | `{status, transcript?: NormalizedTranscript, provider_used?, model? (wire model, null when unknown), diar_model? (null: the STT model diarized), fallback_used?, reason?}` |
| `llm.summarize` | `{text \| transcript: NormalizedTranscript-dict (exactly one, schema-enforced oneOf), language?, model?, provider?, idempotency_key?, purpose_guidance? (≤2000), purpose_label? (≤64), speaker_names? (bool)}` | `{status, summary?, usage?, speaker_name_guesses? + speaker_names? (only when asked), reason?}` |
| `llm.generate_image` | `{prompt, size?, n? (1-10), provider?, timeout_seconds? (>= 1)}` | `{status, images?: [{url? \| data_b64?, mime}], provider_used?, reason?}` — raw results; storage is the caller's job |
| `llm.stt_catalog` | `{}` (no arguments) | `{status, providers: [{name, available, model, pinned_model, supports_diarization, supported_languages, cost_per_hour}], default_provider, fallback_chain, language_routes}` — the addressable STT surface; each `model` is the registration's effective model (the `speech_model` pin, else the configured default). Read-only, writes no PromptLog row |

Every function in that table except `llm.stt_catalog` also accepts the
optional attribution pair `{user_id?, workspace_id?}`, recorded on the
PromptLog row it writes. Both are **optional** — a payload that omits them
stays valid, so no existing host breaks — and **recorded only**: nothing in
this package authorises, entitles, debits or rate-limits on them. They exist
because these schemas are `additionalProperties: false` and product traffic
arrives over comm, so before 0.12.0 every row written by a real pipeline
stage had `user_id = NULL` and the token ledger had no subject to attribute
to. `llm.stt_catalog` writes no row and therefore has nobody to attribute.

**Per-call metering and caller context** (`metering.py`). The same eight
functions (and their task registrations, which reuse the handlers) run inside
a metering scope:

- The request may carry `context: {recording_id?, stage?, run_id?, attempt?}`
  (strings; `attempt` an integer ≥ 0; closed object). Every PromptLog row the
  call inserts gets it as `metadata.context` — stamped in `PromptLog.save()`,
  the one choke point every ledger write passes. Recorded only.
- The reply carries `metering: {provider, model, cost_usd, cost_basis,
  priced_by, input_tokens, output_tokens, thinking_tokens, cache_read_tokens,
  cache_write_tokens, audio_duration_ms, duration_ms, fallback_used, calls}` —
  the SUM over every row the call wrote (an STT or LLM fallback chain, a
  map-reduce summary, an empty-transcript retry), `calls` the number of rows,
  and `provider` / `model` / `priced_by` those of the row that produced the
  result. `cost_basis` of a sum: all-cached → `cached`; any `unpriced` part →
  `unpriced` (the sum is a lower bound); otherwise the parts' basis. A
  checkpoint hit and a prompt-cache hit (which writes no row) report
  `cost_usd: 0, cost_basis: "cached"`. Counters nobody reported are `null`.
  A call refused before any provider was asked carries no `metering` key.
  For transcribe / diarize / rerank / generate_image rows `model` is the
  provider name (that is what the row's `model` column holds).

### Erasure

`PromptLog` holds prompts, system prompts and full model responses, so this
module is a **data owner** in the stapel-gdpr sense. It participates two ways,
and both run the same code (`gdpr.erase_subject`) — an erasure cannot mean one
thing over comm and another in a monolith:

| Path | Entry point | Reached from |
|---|---|---|
| in-process provider | `gdpr.AgentGDPRProvider` (registered in `AgentConfig.ready()`) | a monolith where the gdpr orchestrator runs providers directly |
| comm subscriber | `actions.py` (`gdpr.erasure.requested`) | any deployment that runs `consume_actions` — the only path a service has |

**Subject types claimed: `account`, `workspace`.** Declare them in the host's
`STAPEL_GDPR["DATA_OWNERS"]`:

```python
STAPEL_GDPR = {"DATA_OWNERS": {"agent": ["account", "workspace"], ...}}
```

`account` selects every row with that `user_id` (in every workspace — a
`workspace_id` on an account request is a partition hint for owners that need
one, and narrowing by it would leave the subject's rows in every other tenant);
`workspace` selects every row with that `workspace_id`, including the rows no
user was attributed to. The receipt carries `counts: {"prompt_logs": n}` — rows
touched. Handlers are idempotent: after the first run the subject key matches
nothing, so a redelivery receipts `0`.

**Erasure removes what a person wrote; the bill stays, without the person.**
On every selected row:

| Column | What erasure does |
|---|---|
| `prompt`, `system_prompt`, `response`, `error_message` | scrubbed (the same operation retention performs) |
| `metadata` | cut to `gdpr.LEDGER_METADATA_KEYS` — an allowlist of the accounting dimensions this package writes (`provider`, `priced_by`, `model`, `size`, `n`, `batch_size`, `language`, …). Everything else goes: a caller's annotation, a provider's extra dict, and `audio` (which carries `AudioRef.describe()`, i.e. the URL of the subject's own recording) |
| the ids that **name the subject** (`gdpr.PSEUDONYMIZED_COLUMNS`) | **pseudonymized** — `gdpr.pseudonymize`, an HMAC-SHA256 under the deployment's `SECRET_KEY`, prefixed `erased:`. The fleet's one scheme (`stapel_video.presence.pseudonymize_user`), never a plain digest: a bare hash of a user id is a rainbow table away from being the id again |
| `cost_usd`, `cost_basis`, `audio_duration_ms`, token counters, `model`, `duration_ms`, `status`, `created_at` | **untouched** |

**Which ids get rewritten — exactly the ones that name the subject:**

| Subject | Rewritten | Left alone | Why |
|---|---|---|---|
| `account` | `user_id` | `workspace_id` | The workspace is a living tenant that did not ask to be erased, and its bill must stay queryable by its own id. One member leaving must not erase a third party's ability to read its own ledger |
| `workspace` | `workspace_id` **and** `user_id` | rows in other tenants | Rows inside an erased tenant have no tenant left to belong to. The people keep their accounts elsewhere — those rows are untouched — but this tenant's ledger loses the person too |

The rows are not deleted, because deleting them would silently restate closed
reporting periods: "what did workspace 99 spend in March" is not a question
about whether one of its members still has an account. The pseudonym is
stable, so one subject's rows stay one subject and per-subject totals keep
their arithmetic; it is irreversible without the key. One consequence worth
stating: rotating `SECRET_KEY` changes future pseudonyms, so a subject erased
on both sides of a rotation gets two.

`AgentGDPRProvider.anonymize` **is** `AgentGDPRProvider.delete` (the same
function object): after the scrub the row is numbers plus a pseudonym, which is
what an anonymisation produces, and a second implementation would only drift.
`retention.purge_prompt_logs` is unchanged and still only scrubs text on a
timer: an old row still belongs to a live customer, so its ids stay.

**Scheduled work.** `tasks.get_agent_beat_schedule()` is the beat entry for the
retention purge (canon: same shape as `stapel_gdpr.tasks.get_gdpr_beat_schedule`):

```python
from stapel_agent.tasks import get_agent_beat_schedule

CELERY_BEAT_SCHEDULE = {**get_agent_beat_schedule(), ...}
```

Celery is optional — `tasks.purge_prompt_logs` is a plain callable any scheduler
can invoke, and `PROMPT_LOG_RETENTION_SCHEDULED = True` declares that one does.
A process that runs beat without this entry is reported by `stapel_agent.W017`
at boot; a process with no scheduler known at all by `stapel_agent.W014`. One
gap, one warning — they never fire together.

### Admin categories (`stapel_core.access`, admin-suite AS-5)

`PromptLog` is decorated `@access.ops` and its `ModelAdmin` (`admin.py`)
subclasses `stapel_core.django.admin.base.StapelModelAdmin`: it is the
doc's own `NotificationLog`-shaped delivery/audit ledger, written exclusively
by the `services.py` completion pipeline (`services.complete`/`transcribe`)
— there is no staff add/change/delete workflow through the admin for `ops`
to break. `StapelModelAdmin` now enforces that read-only contract (view
requires HIGH clearance; add/change/delete forbidden for everyone including
the superuser) instead of the three hand-rolled `has_*_permission`
overrides the admin used before this rollout.

No `@access.secret` model exists in this repo. Every LLM/STT/image-gen API
key (`ANTHROPIC_API_KEY`, `OPENAI_COMPAT_API_KEY`, `ELEVENLABS_API_KEY`,
`ASSEMBLYAI_API_KEY`, `WHISPER_API_KEY`, `IMAGES_API_KEY`, ...) is read
lazily from `agent_settings`/Django settings/env at call time (see "Settings"
above) — none is ever persisted to a model field, so there is no credential
carrier to mask.

### CDN refs (`cdn_claims_audit`)

No model here owns media. Prompts, responses, job documents and checkpoints
may quote CDN refs; they are copies, declared in `CDN_EXEMPT_FIELDS`, and the
entity they came from holds the claim. A new text/JSON column needs the same
decision (exempt, or a `CdnRef*` claim) —
`tests/test_cdn_claims_exemptions.py` fails until it has one.

## Anti-patterns

- **Don't put subscription/tp keys here — PAYG only.** Per the design doc
  (`docs/agent-service-and-core-ts.md`): this service authenticates to model vendors
  with pay-as-you-go API keys. Subscription OAuth tokens (Claude Pro/Max) belong to
  the CLI's own auth in hosts that opt into `claude-code` — never read
  `~/.claude/.credentials.json`, never background-refresh tokens.
- **Don't make `claude-code` the default provider in library code.** It is a host
  opt-in for images that ship the CLI; the shipped default stays `anthropic`.
- **Don't turn LLM failures into HTTP 5xx.** The contract is HTTP 200 +
  `{"status": "failure", "reason": ...}`; `stapel-translate`'s `AgentProvider` (and
  any other caller) branches on `status`.
- **Don't fork to add an LLM provider.** Implement the `LlmProvider` ABC in the app
  layer and add ONE settings entry (`STAPEL_AGENT["PROVIDERS"]["acme"] = "dotted.path"`)
  or call `register_provider()` from your `AppConfig.ready()` — the registry merges,
  so the built-ins never need restating.
- **Don't restate the built-in providers when overriding `PROVIDERS`.** The dict is a
  merge overlay, not a replacement — restating them freezes this module's internal
  paths into host settings and breaks when upstream moves a class. Add/override/remove
  only the names you mean to change.
- **Don't fork to add an STT engine either.** Same seam, same rule: implement
  the `SttProvider` ABC in the app layer and add one `STT_PROVIDERS` entry or
  call `register_stt_provider()` from `AppConfig.ready()` (see the GigaAM
  worked example above).
- **Don't send raw audio bytes over comm/HTTP.** The `llm.transcribe` payload
  carries a presigned URL only; the tier that owns bytes uploads them and
  passes a URL (or calls `services.transcribe(AudioRef(data=...))` in-process).
- **Don't fall back across STT providers on fatal errors.** The chain walk is
  for `RetryableTranscriptionError` only — bad audio/auth fails the same way on
  every provider, and retrying would just burn money and mask the real error.
- **Don't store generated images in this module.** The agent returns raw
  results (`url`/`data_b64`) and writes the ledger; folding them into
  stapel-cdn or an asset library is the calling tier's job (system-design §8.8
  gateway verb) — this module never imports storage.
- **Don't log image bytes.** Neither vision inputs nor generation outputs
  belong in `PromptLog` — the ledger records `{count, kinds}` /
  `{count, mimes, bytes_total}` in `metadata`, and `response` stays NULL for
  `generate_image` rows.
- **Don't write `PromptLog` rows by hand or edit them.** The ledger is written by
  `services.complete()` only, and successful rows double as the prompt cache —
  hand-written rows poison cache lookups. The admin is read-only for the same reason.
- **Don't bypass `services.complete()` to call a provider directly.** You would skip
  the cache, the token ledger and the timeout→status mapping.
- **Don't read provider credentials at import time.** Read through `agent_settings`
  at call time (tests and multi-tenant hosts change settings after import).
- **Don't import other `stapel-*` modules.** Callers reach this module via HTTP or
  the `llm.*` comm functions; this module imports only `stapel_core`.

## App-layer override vs upstream contribution — rule of thumb

**App-layer override** (client-owned, no fork) when the change fits an extension point
above: a new/replacement/removed LLM backend (`PROVIDERS` merge entry or
`register_provider()` + `LlmProvider` subclass), a new STT engine (GigaAM, Xiaomi,
Deepgram, ... — `STT_PROVIDERS` entry or `register_stt_provider()` + `SttProvider`
subclass), STT routing (`DEFAULT_STT_PROVIDER` / `STT_FALLBACK_CHAIN` /
`STT_LANGUAGE_ROUTES`), a new image-generation backend (Stability, Ideogram,
... — `IMAGE_PROVIDERS` entry or `register_image_provider()` +
`ImageGenProvider` subclass), different model names (`MODELS`,
`OPENAI_COMPAT_MODELS`, `IMAGES_MODEL`), credentials, cache behaviour
(`CACHE_LOOKUP` / `CACHE_TTL` for the default policy, or a whole
`CACHE_POLICY` swap), request/response payload shape (serializer seams + URL
remount), enabling the CLI provider in a host image.

**Upstream contribution** (Stapel-owned, via the contribution pipeline) when the change
alters module-owned contracts or invariants: new columns/indexes on `PromptLog`
(migrations live here), new `PromptSource`/`PromptStatus` values, changes to the
`LlmProvider`, `SttProvider`, `ImageGenProvider` or `CachePolicy` ABC surfaces, the
`NormalizedTranscript`/`ImageRef`/`GeneratedImage` schemas or the fatal/retryable
error taxonomy, the registry merge semantics, the JSON-extraction rules in
`parsing.py`, the chunking/anchor format in `summary.py`, the provider
content-block mapping for vision, the HTTP/comm response contracts or schemas,
new system checks, new endpoints or comm functions, bug fixes anywhere in this repo.

If a needed seam does not exist (e.g. a streaming surface or per-provider
rate-limiting hooks), the seam itself is an upstream contribution; the code that
plugs into it stays app-layer.
