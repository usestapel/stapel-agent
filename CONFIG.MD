# CONFIG.MD — stapel-agent

Config registry for **stapel-agent** (`static-scaffold-and-config.md` §2). One
row per configuration key the module reads, its **source** (`env` = the process
environment / the `STAPEL_AGENT` settings dict; `vault` = a secret that belongs
in the `stapel_core.secrets` provider seam), what it is for, whether it is
required, and its default.

Every key is read through `agent_settings` (`stapel_agent.conf.AppSettings`,
namespace `STAPEL_AGENT`). Resolution order per key: `settings.STAPEL_AGENT`
dict → a flat Django setting of the same name → environment variable → the
default below. At scaffold time `assemble_scaffold` aggregates this file (under
the `## stapel-agent` owner heading) into the project's root CONFIG.MD; the keys
are read *inside* the lib, so they are library-owned and exempt from CFG003 in a
consuming project.

## stapel-agent

### LLM completion (source: env / vault for keys)

| Key | Source | Purpose | Required | Default |
|-----|--------|---------|----------|---------|
| MODELS | env | size→model-name map for the default (Anthropic) providers (`small`/`medium`/`large`/`xlarge`). A caller may pass an exact Claude model id from `claude_models.py` instead of a size (0.45.0). | no | claude-haiku-4-5 / claude-sonnet-5 / claude-opus-4-8 / claude-fable-5 |
| PROVIDERS | env | overlay merged OVER the built-in provider registry (dotted paths); None/"" removes a name. | no | {} |
| DEFAULT_PROVIDER | env | provider used when a request names none. | no | anthropic |
| ANTHROPIC_API_KEY | vault | Anthropic SDK key (read lazily at call time). | no | (empty) |
| ANTHROPIC_AUTH_TOKEN | vault | Claude subscription OAuth token (`sk-ant-oat01-…`), sent as Bearer + `anthropic-beta: oauth-2025-04-20`; wins over ANTHROPIC_API_KEY. | no | (empty) |
| ANTHROPIC_BASE_URL | env | Anthropic-compatible endpoint (proxy); empty = SDK default. | no | (empty) |
| ANTHROPIC_MODEL_ALIAS_TTL | env | seconds a family alias (`haiku`/`sonnet`/`opus`, also `claude-haiku` …) stays resolved to the newest model listed by `/v1/models`; falls back to a built-in last-known id when the list fails. | no | 86400 |
| OPENAI_COMPAT_BASE_URL | env | any OpenAI-compatible /chat/completions endpoint. | no | (empty) |
| OPENAI_COMPAT_API_KEY | vault | key for the OpenAI-compatible endpoint. | no | (empty) |
| OPENAI_COMPAT_MODELS | env | size→model-name map for the openai-compat provider. | no | {} |
| OPENAI_COMPAT_PROXY | env | outbound proxy for the openai-compat provider only (`socks5h://…` needs `stapel-agent[socks]`, `http://…`). | no | (empty) |
| OPENAI_COMPAT_MAX_TOKENS_PARAM | env | `max_tokens` or `max_completion_tokens` (OpenAI reasoning-era models reject `max_tokens`). | no | max_tokens |
| CLI_BINARY | env | Claude Code CLI binary (opt-in provider). | no | claude |
| CLI_TIMEOUT | env | CLI provider timeout, seconds. | no | 120 |
| MAX_TOKENS | env | max output tokens per completion. Above 21,333 a call streams and collects the final message, because the SDK refuses a non-streaming request that large (0.45.0). | no | 4096 |
| COMPLETION_PRICES | settings | Host rate card for completion models, USD per MTok, `{"<model>": {"input": ..., "output": ...}}`, merged over `pricing.PRICES_USD_PER_MTOK` and winning over it — a negotiated rate, or a price for a model the shipped table does not carry yet (e.g. a new aggregator SKU). An unlisted model is reported by `stapel_agent.W018`. `no_env`: a rate card is a claim about money and belongs in settings.py where a reviewer sees it. | no | {} |

### Speech-to-text (source: env / vault for keys)

| Key | Source | Purpose | Required | Default |
|-----|--------|---------|----------|---------|
| STT_PROVIDERS | env | overlay merged OVER built-in STT providers. | no | {} |
| DEFAULT_STT_PROVIDER | env | STT provider when a request names none. | no | whisper-http |
| STT_FALLBACK_CHAIN | settings | providers tried in order after the default on retryable failure. | no | [] |
| STT_LANGUAGE_ROUTES | settings | {iso-639-1: [provider names]} language routing matrix. | no | {} |
| STT_EXPLICIT_FALLBACKS | settings | {pinned provider: [fallback names]} (0.46.0). A request that pins `provider` and is listed here is tried as `[pinned] + its fallbacks`, with the same walk and record as a routed call (fallback on a retryable failure only; `provider_used`, `fallback_used`, `metadata.attempts`). A pinned provider not listed stays single-name, and `STT_FALLBACK_CHAIN` never applies to a pin. A malformed value degrades to the single-name pin and never raises; W004 names it at startup. | no | {} |
| STT_LANGUAGE_ALIASES | settings | extra language codes this deployment's clients/providers use, mapped onto canonical ones ({"cmn": "zh"}); ISO 639-1 and its 639-2 aliases are built in, anything else is refused unless listed here. | no | {} |
| STT_QUOTA_WATCHDOG | settings | {ENABLED, WARN_RATIO, CRITICAL_RATIO} — the scheduled provider-balance sweep and the alert raised on a live quota refusal. | no | {"ENABLED": True, "WARN_RATIO": 0.10, "CRITICAL_RATIO": 0.02} |
| STT_QA | settings | {MAX_GAP_SECONDS, EMPTY_TRANSCRIPT_MIN_MS} — MAX_GAP_SECONDS: silence between consecutive transcript segments that flags `qa.gap`; 0 disables. EMPTY_TRANSCRIPT_MIN_MS: submitted audio at least this long that comes back with no words and no utterances is a provider failure (`reason: empty`) — metered, not checkpointed, fallback chain walked; 0 disables. | no | {"MAX_GAP_SECONDS": 5.0, "EMPTY_TRANSCRIPT_MIN_MS": 5000} |
| STT_TIMEOUT | env | hard cap (seconds) on one provider's submit+poll cycle. | no | 1800 |
| STT_DOWNLOAD_MAX_BYTES | env | byte cap on an audio-URL download; the transfer aborts mid-stream when crossed. | no | 134217728 |
| STT_DOWNLOAD_TIMEOUT | env | per-socket connect/read timeout for one hop of that download. | no | 30.0 |
| STT_DOWNLOAD_TOTAL_DEADLINE | env | ceiling (seconds) on the whole download incl. redirects; a per-call timeout may only lower it. | no | 300.0 |
| STT_DOWNLOAD_ALLOWED_HOSTS | env | exact-host allowlist for audio URLs, applied to every redirect hop ([] = any public host). | no | [] |
| STT_PRICING_MODULES | env | overlay merged OVER built-in STT rate cards ({provider name: dotted path to a module exposing `estimate_cost()`}); None/"" declares a provider unpriced. | no | {} |
| STT_MODEL_CONFIGS | env | overlay merged OVER the built-in STT model-config catalog ({config id: `ModelConfig`}); None/"" removes a shipped config. | no | {} |
| WHISPER_BASE_URL | env | OpenAI-compatible Whisper endpoint. | no | (empty) |
| WHISPER_API_KEY | vault | Whisper endpoint key (optional for self-hosted). | no | (empty) |
| WHISPER_MODEL | env | Whisper model name. | no | whisper-1 |
| ELEVENLABS_API_KEY | vault | ElevenLabs Scribe key. | no | (empty) |
| ELEVENLABS_STT_URL | env | ElevenLabs speech-to-text URL. | no | https://api.elevenlabs.io/v1/speech-to-text |
| ELEVENLABS_STT_MODEL | env | ElevenLabs STT model. | no | scribe_v2 |
| ELEVENLABS_SUBSCRIPTION_URL | env | ElevenLabs character-allowance endpoint, read by the quota watchdog. | no | https://api.elevenlabs.io/v1/user/subscription |
| ASSEMBLYAI_API_KEY | vault | AssemblyAI key. | no | (empty) |
| ASSEMBLYAI_BASE_URL | env | AssemblyAI base URL. | no | https://api.assemblyai.com |
| ASSEMBLYAI_MODEL | env | AssemblyAI model. | no | universal |

### Diarization — speaker turns (source: env / vault for keys)

| Key | Source | Purpose | Required | Default |
|-----|--------|---------|----------|---------|
| DIARIZATION_PROVIDERS | env | overlay merged OVER built-in diarization providers. | no | {} |
| DEFAULT_DIARIZATION_PROVIDER | env | diarization provider when a request names none. | no | pyannote-http |
| DIARIZATION_TIMEOUT | env | hard cap (seconds) on one diarization request. | no | 1800 |
| PYANNOTE_BASE_URL | env | self-hosted pyannote wrapper (multipart POST {base}/diarize). | no | (empty) |
| PYANNOTE_API_KEY | vault | bearer for that SELF-HOSTED service (often none). | no | (empty) |
| PYANNOTEAI_API_KEY | vault | pyannoteAI **cloud** key — a different service from the self-host bearer above; never share one setting between them. | no | (empty) |
| PYANNOTEAI_BASE_URL | env | pyannoteAI cloud job API base. | no | https://api.pyannote.ai/v1 |
| PYANNOTEAI_MODEL | env | cloud model pin (`precision-2` flagship; the open-weights ladder is a different quality point). | no | precision-2 |
| PYANNOTEAI_EXCLUSIVE | env | ask the cloud for the non-overlapping speaker layer. | no | true |

### Image generation (source: env / vault for keys)

| Key | Source | Purpose | Required | Default |
|-----|--------|---------|----------|---------|
| IMAGE_PROVIDERS | env | overlay merged OVER built-in image providers. | no | {} |
| DEFAULT_IMAGE_PROVIDER | env | image provider when a request names none. | no | openai-images |
| IMAGES_BASE_URL | env | OpenAI-compatible /images/generations endpoint (falls back to OPENAI_COMPAT_*). | no | (empty) |
| IMAGES_API_KEY | vault | image endpoint key (falls back to OPENAI_COMPAT_API_KEY). | no | (empty) |
| IMAGES_MODEL | env | image model name; empty = omitted from request. | no | (empty) |

### Prompt cache (source: env)

| Key | Source | Purpose | Required | Default |
|-----|--------|---------|----------|---------|
| CACHE_LOOKUP | env | per-source cache-by-prompt toggle {source: bool}. | no | {llm_facade: false, translate: true, summarize: false} |
| CACHE_TTL | env | seconds; cached rows older than this are ignored. | no | 604800 |
| CACHE_ALLOW_UNSCOPED | env | sources declared non-personal, so a call without user_id may use the shared cache; empty = an unscoped call skips the cache. | no | [] |
| PROMPT_LOG_RETENTION_DAYS | env | age after which `purge_prompt_logs` scrubs a ledger row's text (counters kept); None = no limit. **0.14.0: default 90 → 30**, matching the platform's 30-day purge SLA — a host that needs 90 states 90. | no | 30 |
| EMBEDDING_PRICES | settings | Host rate card for embedding models, USD per MTok of INPUT, merged over `pricing.EMBEDDING_PRICES_USD_PER_MTOK` and winning over it. `{"<model>": 0.0}` declares a model you host and are not billed per query — that row lands at 0.00 with `cost_basis=pricing_estimate`, which is a different row from one nobody costed (NULL / `unpriced`). An unlisted model is reported by `stapel_agent.W018`. `no_env`: a rate card is a claim about money and belongs in settings.py where a reviewer sees it. | no | {} |
| PROMPT_LOG_RETENTION_SCHEDULED | env | the operator declares that a scheduler this process cannot see (cron, systemd timer, CronJob) runs the purge. False + no beat entry = `stapel_agent.W014`/`W017` at boot. A beat entry for `stapel_agent.tasks.purge_prompt_logs` is detected and needs no declaration. | no | False |
| MODEL_SIZE_CEILING_ENTITLEMENT | env | entitlement key (STAPEL_BILLING plan catalog) that caps how far up the `MODELS` size ladder a caller's plan reaches; unset = seam closed, no billing lookup at all. | no | (none) |
| CACHE_POLICY | env | dotted path to a CachePolicy subclass (the cache seam). | no | stapel_agent.cache.PromptLogCachePolicy |

### Checkpoints — a paid call is never bought twice (source: settings, `no_env`)

A priced provider call's result is stored under a key made of that call's
inputs the instant the provider answers, and BEFORE anything downstream
runs. A retry from any layer resumes AFTER the spend. See
`stapel_agent.checkpoint`; the keys are `no_env` because an environment
variable in a shared shell must not be able to put a deployment back to
paying for every retry.

| Key | Source | Purpose | Required | Default |
|-----|--------|---------|----------|---------|
| CHECKPOINT_ENABLED | settings | master switch. False = every retry above this library pays the provider again. | no | True |
| CHECKPOINT_SURFACES | settings | which priced surfaces checkpoint, by name. `embed` is the one with a real trade behind it (cheapest call, biggest stored value). | no | [transcribe, diarize, complete, embed, rerank, generate_image] |
| CHECKPOINT_TTL_SECONDS | settings | seconds a NON-audio checkpoint is resumable for. Deliberately short — a retry ladder's life, not a product cache's: a long window would silently turn the completion facade into the cache `CACHE_LOOKUP` leaves off. | no | 900 |
| STT_RESULT_TTL_SECONDS | settings | seconds a transcribe/diarize checkpoint is resumable for. A week, because the input is a fixed stored file and re-running a pipeline should cost nothing. | no | 604800 |

## Per-call fields of `llm.complete` (0.45.0)

These are sent with each call, not read from settings. A host sets them, so they are listed here.

| Field | Values | What the library does |
|-------|--------|-----------------------|
| `thinking` | `disabled`, `adaptive`, `between_tools` | `disabled` is sent as the value the model takes to turn thinking off: `between_tools` on claude-sonnet-5-5 (at effort `high` or lower), `disabled` on the older models. A model that cannot turn thinking off (claude-fable-5-2, claude-opus-5-5, ...) and a combination the docs answer with 400 are refused before the call. |
| `effort` | `low`, `medium`, `high`, `xhigh`, `max` | Sent as `output_config.effort`; omitted, it is not on the wire. A level the model does not take is refused before the call. A backend without effort ignores it with a logged warning. |
| `model` | a size, or an exact Claude id from `claude_models.py` | An exact id is used as given and recorded in the ledger's `model` column. Its size-ceiling rank is the size the host configured for that id, or the largest size when none does. |
| `max_tokens` | up to the model's output limit | Above 21,333 the call streams and collects the final message; the result is the same. |
| `stop_reason` | `refusal` | A declined request ends as the failure reason `refusal` (an input failure), and the provider chain stops. |
