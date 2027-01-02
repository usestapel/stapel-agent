"""Settings namespace for stapel-agent.

All configuration is read through ``agent_settings`` (lazily, at call
time) instead of module-level ``os.getenv`` — so tests and host projects
can override any key via ``settings.STAPEL_AGENT``, a flat Django setting
of the same name, or an environment variable::

    STAPEL_AGENT = {
        "DEFAULT_PROVIDER": "openai-compat",
        "OPENAI_COMPAT_BASE_URL": "https://api.deepseek.com/v1",
        "OPENAI_COMPAT_API_KEY": "sk-...",
        "OPENAI_COMPAT_MODELS": {"small": "deepseek-chat"},
    }

``PROVIDERS`` entries are **merged over** the built-in registry
(``stapel_agent.providers.BUILTIN_PROVIDERS``) — adding one custom
provider does not require restating the built-ins, and setting a name to
``None``/``""`` removes it. Values are dotted paths to ``LlmProvider``
subclasses, resolved lazily per request in ``services.get_provider``
(not via ``import_strings`` — an unknown or broken provider must degrade
to a ``status: failure`` response, never an import-time crash).
"""
from stapel_core.conf import AppSettings

#: Keys that must never resolve from an environment variable.
#:
#: ``AppSettings`` falls back to ``os.environ[KEY]`` for every key not listed
#: here, and these names are generic enough (``CLI_BINARY``, ``CACHE_POLICY``,
#: ``MAX_TOKENS``, ``DEFAULT_PROVIDER``) that a same-named variable in a shared
#: pod, a compose file or a CI image would land on them by accident. What they
#: decide is not configuration-shaped:
#:
#: * ``CLI_BINARY`` is argv[0] of a ``subprocess.run`` (providers/claude_cli),
#:   so an env var would pick the EXECUTABLE this process spawns;
#: * ``CACHE_POLICY`` is an ``import_strings`` key — an env var becomes an
#:   ``import_string()`` call, i.e. arbitrary in-process code selection;
#: * the ``*_PROVIDERS`` overlays, the ``DEFAULT_*`` names and the STT routes
#:   choose which adapter class serves a call;
#: * the ``STT_DOWNLOAD_*`` keys are the SSRF/DoS ceilings on a caller-supplied
#:   URL, and the ``CACHE_*``/``PROMPT_LOG_*``/``MODEL_SIZE_CEILING_ENTITLEMENT``
#:   keys are the tenancy, retention and entitlement gates. A ceiling an
#:   outsider can raise is not a ceiling.
#:
#: They still resolve through ``settings.STAPEL_AGENT``, a flat Django setting
#: or the default — the deployment states them where they are reviewable. Note
#: what is deliberately NOT here: ``*_API_KEY``, ``*_BASE_URL``/``*_URL`` and
#: the model names. Those are per-deployment credentials and endpoints, and the
#: environment is their canonical channel.
NO_ENV = (
    # Code selection.
    "CACHE_POLICY",
    "CLI_BINARY",
    "PROVIDERS",
    "DEFAULT_PROVIDER",
    # Which provider answers when the first cannot is code selection, and
    # a second bill: it is stated in settings.py where a reviewer sees it,
    # never assembled from a shell variable.
    "PROVIDER_FALLBACK_CHAIN",
    "STT_PROVIDERS",
    "DEFAULT_STT_PROVIDER",
    "STT_FALLBACK_CHAIN",
    "STT_LANGUAGE_ROUTES",
    # The fallbacks of an explicitly pinned provider decide which adapter serves
    # a pinned call, the same class of decision as the two routing keys above.
    "STT_EXPLICIT_FALLBACKS",
    # An alias picks WHICH route (and therefore which adapter) a call
    # takes, so it belongs beside the routes it feeds, not in a shell.
    "STT_LANGUAGE_ALIASES",
    "STT_PRICING_MODULES",
    "STT_MODEL_CONFIGS",
    "DIARIZATION_PROVIDERS",
    "DEFAULT_DIARIZATION_PROVIDER",
    "EMBEDDING_PROVIDERS",
    "DEFAULT_EMBEDDING_PROVIDER",
    # A rate card is a claim about money. Like STT_PRICING_MODULES it is
    # stated in settings.py where a reviewer sees it, never assembled from
    # an environment variable in a shared shell.
    "EMBEDDING_PRICES",
    "COMPLETION_PRICES",
    "RERANK_PROVIDERS",
    "DEFAULT_RERANK_PROVIDER",
    "IMAGE_PROVIDERS",
    "DEFAULT_IMAGE_PROVIDER",
    # Ceilings — cost, time and the guarded download.
    "MAX_TOKENS",
    "CLI_TIMEOUT",
    "STT_TIMEOUT",
    "STT_DOWNLOAD_MAX_BYTES",
    "STT_DOWNLOAD_TIMEOUT",
    "STT_DOWNLOAD_TOTAL_DEADLINE",
    "STT_DOWNLOAD_ALLOWED_HOSTS",
    "STT_DOWNLOAD_ALLOW_ANY_HOST",
    "STT_SEGMENTATION",
    # Both are dict-shaped, and both are gates rather than endpoints: the
    # watchdog decides whether the empty-wallet alert exists at all, and
    # STT_QA decides whether a hole in a transcript is reported. A gate an
    # outsider can close is not a gate.
    "STT_QUOTA_WATCHDOG",
    "STT_QA",
    "DIARIZATION_TIMEOUT",
    "EMBEDDINGS_TIMEOUT",
    "RERANK_TIMEOUT",
    # Tenancy and retention gates.
    "CACHE_LOOKUP",
    "CACHE_TTL",
    "CACHE_ALLOW_UNSCOPED",
    # The checkpoint gate is a money-safety decision (see
    # stapel_agent.checkpoint): an environment variable in a shared shell
    # must not be able to switch a deployment back to paying for every
    # retry, nor to widen the window a stored transcript lives in.
    "CHECKPOINT_ENABLED",
    "CHECKPOINT_SURFACES",
    "CHECKPOINT_TTL_SECONDS",
    "STT_RESULT_TTL_SECONDS",
    "PROMPT_LOG_RETENTION_DAYS",
    "PROMPT_LOG_RETENTION_SCHEDULED",
    "MODEL_SIZE_CEILING_ENTITLEMENT",
)

#: Values an environment variable (or a hand-written string in a settings
#: dict) may spell "yes" with. ``AppSettings`` does no coercion — it hands
#: back the raw string — and ``bool("false")`` is True, so a boolean read
#: straight through ``bool()`` reverses the operator's intent. Every boolean
#: key in this namespace goes through an accessor below instead.
_TRUTHY = {"1", "true", "yes", "on"}

agent_settings = AppSettings(
    "STAPEL_AGENT",
    defaults={
        # Size → model-name map used by the default (Anthropic-flavoured)
        # providers. OpenAI-compatible hosts override per-size names via
        # OPENAI_COMPAT_MODELS instead.
        "MODELS": {
            "small": "claude-haiku-4-5-20251001",
            "medium": "claude-sonnet-5",
            "large": "claude-opus-4-8",
            "xlarge": "claude-fable-5",
        },
        # Overlay merged OVER providers.BUILTIN_PROVIDERS (anthropic /
        # openai-compat / claude-code): add or override entries here,
        # None/"" removes a name. Resolved lazily per request via
        # import_string in services.get_provider(name).
        "PROVIDERS": {},
        "DEFAULT_PROVIDER": "anthropic",
        # Who answers when DEFAULT_PROVIDER cannot — the text twin of
        # STT_FALLBACK_CHAIN, and empty for the same reason that one is:
        # a second provider is a second bill, so a deployment states it.
        #
        # The chain is walked for every condition that is the PROVIDER's
        # (out of credits, a spending limit, a refused key, a 5xx, a
        # model it does not carry) and never for one that is the
        # REQUEST's — see stapel_agent.failures. Until 0.28.0 there was
        # no chain at all and every one of those conditions ended the
        # caller's work: a client's summariser answered 403 "used all
        # available credits" and a day of recordings completed with no
        # summary (2026-09-20).
        "PROVIDER_FALLBACK_CHAIN": [],
        # How often ONE provider's out-of-credits refusals may raise an
        # ERROR + alert. An exhausted account refuses once per customer
        # upload; a page per upload is a page nobody reads.
        "PROVIDER_ALERT_INTERVAL_SECONDS": 3600,
        # Anthropic SDK (read lazily at call time, never frozen at import).
        "ANTHROPIC_API_KEY": "",
        # A Claude subscription OAuth token (sk-ant-oat01-...), sent as a
        # Bearer with the oauth beta header. Wins over ANTHROPIC_API_KEY.
        "ANTHROPIC_AUTH_TOKEN": "",
        # Anthropic-compatible endpoint (a proxy); empty = the SDK default.
        "ANTHROPIC_BASE_URL": "",
        # Seconds a resolved family alias (haiku/sonnet/opus -> newest
        # model id from GET /v1/models) is cached.
        "ANTHROPIC_MODEL_ALIAS_TTL": 86400,
        # Any OpenAI-compatible /chat/completions endpoint
        # (OpenAI, DeepSeek, MiMo, GLM, Kimi, ...).
        "OPENAI_COMPAT_BASE_URL": "",
        "OPENAI_COMPAT_API_KEY": "",
        # Optional size → model-name map for the openai-compat provider,
        # e.g. {"small": "gpt-4o-mini", "medium": "gpt-4o"}. Missing sizes
        # fall back to MODELS[size].
        "OPENAI_COMPAT_MODELS": {},
        # Outbound proxy for the openai-compat provider ONLY (not a
        # process-wide HTTPS_PROXY, which would drag every other fetch
        # through it): "socks5h://host:port" or "http://host:port".
        # SOCKS needs the `socks` extra (PySocks); W016 says so at boot.
        "OPENAI_COMPAT_PROXY": "",
        # "max_tokens" (most compatible hosts) or "max_completion_tokens"
        # (OpenAI's reasoning-era models reject the former with HTTP 400).
        "OPENAI_COMPAT_MAX_TOKENS_PARAM": "max_tokens",
        # Claude Code CLI provider (opt-in only, never the default).
        "CLI_BINARY": "claude",
        "CLI_TIMEOUT": 120,
        "MAX_TOKENS": 4096,
        # Host rate card for completion models, USD per MTok, merged OVER
        # pricing.PRICES_USD_PER_MTOK and winning over it — same merge
        # semantics as EMBEDDING_PRICES below, and the same shape as a row
        # in that table: ``{"<model>": {"input": ..., "output": ...}}``.
        # Two things only this can say:
        #   * a NEGOTIATED rate the shipped table cannot know (it is a fact
        #     about this deployment's invoice, and the published list price
        #     is only the default);
        #   * a price for a model the shipped table has never heard of, e.g.
        #     a new aggregator SKU — see pricing._normalize_model for how a
        #     vendor-prefixed id (``"x-ai/grok-4.20"``) resolves against
        #     both this overlay and the shipped table.
        # A model absent from both lands at cost_usd=0.0,
        # cost_basis=unpriced, and stapel_agent.W018 names it at
        # ``manage.py check`` time — the completion analogue of
        # EMBEDDING_PRICES' own W018 coverage.
        "COMPLETION_PRICES": {},
        # ── STT (speech-to-text) ────────────────────────────────
        # Overlay merged OVER stt.BUILTIN_STT_PROVIDERS (whisper-http /
        # elevenlabs / assemblyai) — same merge semantics as PROVIDERS.
        "STT_PROVIDERS": {},
        "DEFAULT_STT_PROVIDER": "whisper-http",
        # Providers tried in order after the default on RETRYABLE failure
        # (fatal errors never fall back).
        "STT_FALLBACK_CHAIN": [],
        # Language matrix: {iso-639-1: [provider names]}. An explicit
        # `provider` in the request wins over this; this wins over
        # DEFAULT_STT_PROVIDER + STT_FALLBACK_CHAIN.
        # Since 0.25.0 the keys are CANONICALISED before the lookup, so
        # {"ru": ...} fires for "ru", "rus" and "RUS" alike, and a region
        # is a key of its own: {"pt-BR": [...], "pt": [...]} routes
        # Brazilian Portuguese separately, which the old region-stripping
        # lookup could not express.
        "STT_LANGUAGE_ROUTES": {},
        # Fallbacks for an EXPLICITLY requested provider (the request's
        # `provider`): {provider name: [fallback names]}. A listed provider is
        # tried as [provider] + its fallbacks, with the same walk and the same
        # record (provider_used, fallback_used, attempts) as a routed call. A
        # provider NOT listed keeps its single-name chain, exactly as before
        # 0.46.0, and STT_FALLBACK_CHAIN never applies to a pin. Settings only
        # (NO_ENV): it decides which provider serves a pinned call.
        "STT_EXPLICIT_FALLBACKS": {},
        # Extra language codes this deployment's clients or providers use,
        # mapped onto a canonical one: {"cmn": "zh", "yue": "zh-HK"}. ISO
        # 639-3 has thousands of codes with no 639-1 equivalent and this
        # package is not their registry — a code outside ISO 639-1 (and
        # its 639-2 aliases, which are built in) is REFUSED unless it is
        # named here, where a reviewer sees it. See stt/languages.py.
        "STT_LANGUAGE_ALIASES": {},
        # Hard cap (seconds) on one provider's submit+poll cycle.
        "STT_TIMEOUT": 1800,
        # Audio-download guards (AudioRef.read_bytes → stapel_core.net).
        # The URL in an AudioRef comes from the request payload, so this is
        # an SSRF sink and a memory sink: a caller must not be able to make
        # a worker hold an arbitrary body for an arbitrary time. Both are
        # ceilings — a per-call timeout argument may lower them, never raise
        # them.
        "STT_DOWNLOAD_MAX_BYTES": 128 * 1024 * 1024,
        # Per-socket connect/read timeout for one hop.
        "STT_DOWNLOAD_TIMEOUT": 30.0,
        # Whole download, redirects included. A per-socket timeout alone
        # bounds nothing against a server that trickles one byte per window.
        "STT_DOWNLOAD_TOTAL_DEADLINE": 300.0,
        # Exact-host allowlist for audio URLs. Deployments pass presigned
        # URLs from their own object store: listing it here turns the
        # SSRF-shaped surface into a fetch of one known origin.
        "STT_DOWNLOAD_ALLOWED_HOSTS": [],
        # Where one utterance ends and the next begins — see
        # stt/segmentation.py, whose defaults are derived from 94 608 real
        # word gaps. Keys: gap_seconds, max_seconds, max_chars,
        # min_seconds, min_words. Empty = the measured defaults.
        "STT_SEGMENTATION": {},
        # The provider-balance watchdog (stt/quota.py). ENABLED gates BOTH
        # the scheduled sweep and the alert raised on a live `reason:
        # quota` refusal — one switch, so turning it off cannot leave half
        # the mechanism running. The ratios are of the allowance still
        # UNSPENT: WARN_RATIO 0.10 = "plan a top-up", CRITICAL_RATIO 0.02 =
        # "do it now". Providers that expose no balance endpoint are
        # simply absent from the sweep; the refusal path still covers them.
        "STT_QUOTA_WATCHDOG": {
            "ENABLED": True,
            "WARN_RATIO": 0.10,
            "CRITICAL_RATIO": 0.02,
        },
        # Transcript QA (stt/qa.py) — the checks run on a provider's answer
        # before it leaves services.transcribe. MAX_GAP_SECONDS is the
        # silence between two consecutive segments that stops looking like
        # a pause and starts looking like lost audio; 5.0 is an order of
        # magnitude above p99 of the measured word-gap distribution (1.58s,
        # see stt/segmentation.py) and above this package's own
        # utterance-cut threshold. 0 disables the check.
        # EMPTY_TRANSCRIPT_MIN_MS: submitted audio at least this long that
        # comes back with no words and no utterances is a provider that
        # did not deliver — metered, not checkpointed, and the fallback
        # chain walks on. Below it, silence is an answer. 0 disables.
        "STT_QA": {"MAX_GAP_SECONDS": 5.0, "EMPTY_TRANSCRIPT_MIN_MS": 5000},
        # What an EMPTY allowlist means. False (the default) = refuse the
        # download: an unconfigured deployment must not be one where any
        # caller-supplied host on the public internet is fetchable, and
        # "we forgot to fill the list" must not read the same as "any host
        # is fine". True restores the pre-0.10 behaviour — every public
        # host, with the fetcher's private/loopback/metadata guards still
        # applied — for hosts that genuinely accept arbitrary origins.
        # Ignored when the allowlist is non-empty: the list wins.
        "STT_DOWNLOAD_ALLOW_ANY_HOST": False,
        # Overlay merged OVER stt.pricing.BUILTIN_STT_PRICING_MODULES —
        # {provider name: dotted path to a module exposing estimate_cost()}.
        # A host that registered its own STT adapter registers its rate card
        # here, under the SAME name; None/"" declares a provider unpriced.
        "STT_PRICING_MODULES": {},
        # Overlay merged OVER stt.model_configs.BUILTIN_STT_MODEL_CONFIGS —
        # {config id: ModelConfig}. Same merge semantics as STT_PROVIDERS:
        # add one profile without restating the shipped ones, None/"" removes.
        "STT_MODEL_CONFIGS": {},
        # OpenAI-compatible Whisper endpoint (OpenAI API or self-hosted
        # faster-whisper). Key optional — self-hosted often has none.
        "WHISPER_BASE_URL": "",
        "WHISPER_API_KEY": "",
        "WHISPER_MODEL": "whisper-1",
        # ElevenLabs Scribe.
        "ELEVENLABS_API_KEY": "",
        "ELEVENLABS_STT_URL": "https://api.elevenlabs.io/v1/speech-to-text",
        "ELEVENLABS_STT_MODEL": "scribe_v2",
        # The account's character allowance, read by the quota watchdog
        # (stt/quota.py). Its own key rather than a path derived from
        # ELEVENLABS_STT_URL: a deployment behind a proxy that rewrites
        # one of the two would otherwise have the watchdog silently ask
        # the wrong origin.
        "ELEVENLABS_SUBSCRIPTION_URL": (
            "https://api.elevenlabs.io/v1/user/subscription"
        ),
        # AssemblyAI (async submit+poll).
        "ASSEMBLYAI_API_KEY": "",
        "ASSEMBLYAI_BASE_URL": "https://api.assemblyai.com",
        "ASSEMBLYAI_MODEL": "universal",
        # Deepgram (synchronous /v1/listen, raw-bytes body).
        "DEEPGRAM_API_KEY": "",
        "DEEPGRAM_BASE_URL": "https://api.deepgram.com",
        "DEEPGRAM_MODEL": "nova-3",
        # Gladia (async upload+create+poll).
        "GLADIA_API_KEY": "",
        "GLADIA_BASE_URL": "https://api.gladia.io",
        "GLADIA_MODEL": "solaria-1",
        # Soniox (async upload+create+poll+fetch, mandatory cleanup).
        "SONIOX_API_KEY": "",
        "SONIOX_BASE_URL": "https://api.soniox.com",
        "SONIOX_MODEL": "stt-async-v5",
        # Speechmatics (async submit+poll+fetch). Melia 1 exists in
        # EU1/US1 only — the base URL selects the region.
        "SPEECHMATICS_API_KEY": "",
        "SPEECHMATICS_BASE_URL": "https://eu1.asr.api.speechmatics.com",
        "SPEECHMATICS_MODEL": "melia-1",
        # xAI STT (single synchronous multipart POST; the endpoint has NO
        # model parameter — nothing to pin).
        "XAI_API_KEY": "",
        "XAI_STT_URL": "https://api.x.ai/v1/stt",
        # ── Diarization (speaker turns) ─────────────────────────
        # Overlay merged OVER diarization.BUILTIN_DIARIZATION_PROVIDERS
        # (pyannote-http) — same merge semantics as PROVIDERS/STT_PROVIDERS.
        "DIARIZATION_PROVIDERS": {},
        "DEFAULT_DIARIZATION_PROVIDER": "pyannote-http",
        # Hard cap (seconds) on one diarization request.
        "DIARIZATION_TIMEOUT": 1800,
        # Self-hosted pyannote wrapper service (plain HTTP multipart
        # POST {base}/diarize). Key optional — self-hosted often has none.
        "PYANNOTE_BASE_URL": "",
        "PYANNOTE_API_KEY": "",
        # pyannoteAI CLOUD (api.pyannote.ai — billed job API). A SEPARATE
        # credential from the self-host bearer above on purpose: same
        # vendor name, different service, and one shared key setting
        # silently sends a self-host token to the cloud (or back).
        # MODEL defaults to the flagship precision-2; EXCLUSIVE asks for
        # the non-overlapping speaker layer (per-call override lives in
        # provider_options).
        "PYANNOTEAI_API_KEY": "",
        "PYANNOTEAI_BASE_URL": "https://api.pyannote.ai/v1",
        "PYANNOTEAI_MODEL": "precision-2",
        "PYANNOTEAI_EXCLUSIVE": True,
        # ── Embeddings ──────────────────────────────────────────
        # Overlay merged OVER embeddings.BUILTIN_EMBEDDING_PROVIDERS
        # (openai-embeddings / embeddings-http) — same merge semantics.
        "EMBEDDING_PROVIDERS": {},
        "DEFAULT_EMBEDDING_PROVIDER": "openai-embeddings",
        # Hard cap (seconds) on one embeddings request.
        "EMBEDDINGS_TIMEOUT": 120,
        # OpenAI-compatible /embeddings endpoint (base URL includes /v1,
        # like OPENAI_COMPAT_BASE_URL). Both fall back to the
        # OPENAI_COMPAT_* pair, so a host already on an OpenAI-flavoured
        # stack configures nothing extra.
        "EMBEDDINGS_BASE_URL": "",
        "EMBEDDINGS_API_KEY": "",
        # Proxy for the ONE request the embeddings provider makes
        # (`proxies=`, never a process-wide HTTPS_PROXY — same reasoning
        # as OPENAI_COMPAT_PROXY). Falls back to OPENAI_COMPAT_PROXY only
        # while EMBEDDINGS_BASE_URL is ALSO falling back: the proxy
        # belongs to the endpoint, and a deployment that points its
        # embeddings at a local server must not find it unreachable
        # through the LLM's tunnel. socks* URLs need stapel-agent[socks].
        "EMBEDDINGS_PROXY": "",
        "EMBEDDINGS_MODEL": "text-embedding-3-small",
        # Host rate card for embedding models, USD per MTok of INPUT,
        # merged OVER pricing.EMBEDDING_PRICES_USD_PER_MTOK and winning
        # over it. Two things only this can say:
        #   {"bge-m3": 0.0}  — "I host this one and am not billed per
        #       query". A declared zero is an ANSWER: the row lands at
        #       0.00 with cost_basis=pricing_estimate, which is not the
        #       same row as one nobody costed (NULL / unpriced).
        #   {"text-embedding-3-small": 0.005} — a negotiated rate, which
        #       is a fact about this deployment's invoice and beats the
        #       published list price.
        # The shipped table deliberately carries no zero entries: a
        # library asserting a price about somebody else's endpoint is the
        # same fabrication as guessing a published one.
        "EMBEDDING_PRICES": {},
        # Generic self-hosted embeddings server (POST {base}/embed,
        # {"texts": [...]} → {"vectors": [[...]]}; model fixed
        # server-side — bge-m3 / multilingual-e5 class). Key optional.
        "EMBEDDINGS_HTTP_BASE_URL": "",
        "EMBEDDINGS_HTTP_API_KEY": "",
        # ── Rerank ──────────────────────────────────────────────
        # Overlay merged OVER rerank.BUILTIN_RERANK_PROVIDERS
        # (deepinfra-rerank / rerank-http) — same merge semantics.
        "RERANK_PROVIDERS": {},
        "DEFAULT_RERANK_PROVIDER": "deepinfra-rerank",
        # Hard cap (seconds) on one rerank request.
        "RERANK_TIMEOUT": 120,
        # DeepInfra inference API (POST {base}/inference/{model}); the
        # base URL includes /v1. RERANK_API_KEY is the DeepInfra key —
        # app layers alias their DEEPINFRA_API_KEY onto it.
        "RERANK_BASE_URL": "https://api.deepinfra.com/v1",
        "RERANK_API_KEY": "",
        "RERANK_MODEL": "Qwen/Qwen3-Reranker-8B",
        # Generic self-hosted reranker speaking the TEI /rerank dialect
        # (POST {base}/rerank, {"query", "texts"} → [{"index", "score"}];
        # model fixed server-side). Keyless — the self-host fallback.
        "RERANK_HTTP_BASE_URL": "",
        # ── Image generation ────────────────────────────────────
        # Overlay merged OVER images.BUILTIN_IMAGE_PROVIDERS
        # (openai-images) — same merge semantics as PROVIDERS/STT_PROVIDERS.
        "IMAGE_PROVIDERS": {},
        "DEFAULT_IMAGE_PROVIDER": "openai-images",
        # OpenAI-compatible /images/generations endpoint. Both fall back
        # to the OPENAI_COMPAT_* pair, so a host already on an
        # OpenAI-flavoured stack configures nothing extra.
        "IMAGES_BASE_URL": "",
        "IMAGES_API_KEY": "",
        # Optional model name ("gpt-image-1", "flux-schnell", ...);
        # empty = omitted from the request (single-model servers).
        "IMAGES_MODEL": "",
        # Per-source cache-by-prompt toggle: a repeated identical
        # prompt+system_prompt within CACHE_TTL returns the stored response
        # without calling the provider. Sources missing from the dict
        # default to off.
        "CACHE_LOOKUP": {"llm_facade": False, "translate": True, "summarize": False},
        # Seconds; cached rows older than this are ignored (7 days).
        "CACHE_TTL": 604800,
        # Sources whose content is declared NON-personal and may therefore
        # use the shared, tenant-less cache when a call supplies no
        # user_id. Empty = fail closed: an unscoped call skips the cache
        # rather than risk serving one tenant's answer to another
        # (AGENT-02). Add "translate" here only if the strings translated
        # in that deployment are UI copy, never user content.
        "CACHE_ALLOW_UNSCOPED": [],
        # ── Checkpoints (stapel_agent.checkpoint) ──────────────────────
        # A priced provider call's result is stored under a key made of
        # that call's inputs, the instant the provider answers and BEFORE
        # anything downstream runs. A retry from any layer resumes AFTER
        # the spend instead of buying the same answer again. On by
        # default: the measured incident this closes is one 148-minute
        # recording transcribed six times because the REPLY failed.
        "CHECKPOINT_ENABLED": True,
        # Seconds a non-audio checkpoint (complete/embed/rerank/image) is
        # resumable for. Deliberately SHORT — the length of a retry
        # ladder, not of a product cache. A long window here would
        # silently turn the completion facade into the cache that
        # CACHE_LOOKUP leaves off by default, and hand a caller the same
        # sample twice when it asked for two.
        "CHECKPOINT_TTL_SECONDS": 900,
        # Which priced surfaces checkpoint. All of them by default; a
        # host may drop one by NAME (never by the size of a particular
        # answer — see checkpoint.enabled). "embed" is the one with a
        # real trade behind it: the cheapest priced call, the biggest
        # stored value.
        "CHECKPOINT_SURFACES": [
            "transcribe",
            "diarize",
            "complete",
            "embed",
            "rerank",
            "generate_image",
        ],
        # Seconds a transcription checkpoint is resumable for (7 days).
        # The audio pair gets its own window because the input is a fixed
        # stored file, the call is the most expensive one in the package,
        # and a deliberate re-run of a pipeline should cost nothing —
        # which is what makes "reprocess this recording" a safe button.
        "STT_RESULT_TTL_SECONDS": 604800,
        # Days after which a PromptLog row's TEXT (prompt, system prompt,
        # response, error) is scrubbed by ``purge_prompt_logs`` — the row
        # and its token counters stay for accounting. None = no retention
        # limit, and the host owes the regulator an explanation.
        # 30 since 0.14.0 (was 90): the deletion-lifecycle spec puts every
        # subject's purge SLA at 30 days, and a library default that keeps
        # content three times longer than the platform's own promise is a
        # default that quietly breaks it. A host that needs 90 states 90.
        "PROMPT_LOG_RETENTION_DAYS": 30,
        # The host declares that its scheduler runs `purge_prompt_logs`
        # (cron, systemd timer, k8s CronJob — anything this process cannot
        # see). False = checks.check_prompt_log_retention_is_scheduled
        # warns at boot, because a retention window nothing executes is a
        # number in a settings file, not a policy: the prompts and full
        # responses stay in the table forever while the config says 90
        # days. A beat schedule that runs the job is detected and silences
        # the warning without this flag.
        "PROMPT_LOG_RETENTION_SCHEDULED": False,
        # Entitlement key (STAPEL_BILLING's plan catalog) that caps the
        # MODEL_SIZES a caller may request — see services.resolve_size_ceiling.
        # None (default): the seam is closed, every deployment's behaviour
        # is byte-identical to before this key existed. Set it to a key name
        # (e.g. "llm.model_size_ceiling") to have billing.check_entitlement's
        # int value (a 1-based rank into MODEL_SIZES) cap what a caller with
        # a resolvable user_id may ask for; a request above the ceiling is
        # refused (REASON_MODEL_SIZE_CEILING), never silently downgraded.
        "MODEL_SIZE_CEILING_ENTITLEMENT": None,
        # Dotted path to a stapel_agent.cache.CachePolicy subclass — the
        # cache seam. The default implements the PromptLog+TTL behaviour;
        # swap for Redis/no-op without forking.
        "CACHE_POLICY": "stapel_agent.cache.PromptLogCachePolicy",
    },
    import_strings=("CACHE_POLICY",),
    no_env=NO_ENV,
)


def _flag(key: str) -> bool:
    """Read one boolean key without the ``bool("false") is True`` trap.

    Falls back to the shipped default when Django settings are not
    configured, so this stays usable outside a Django process (the STT
    download path is importable on its own — see ``stt.base._limit``).
    """
    try:
        value = getattr(agent_settings, key)
    except Exception:  # Django absent or settings not configured
        value = agent_settings.defaults[key]
    if isinstance(value, str):
        return value.strip().lower() in _TRUTHY
    return bool(value)


def stt_download_allow_any_host() -> bool:
    """``STT_DOWNLOAD_ALLOW_ANY_HOST`` as a bool (see that key)."""
    return _flag("STT_DOWNLOAD_ALLOW_ANY_HOST")


def prompt_log_retention_scheduled() -> bool:
    """``PROMPT_LOG_RETENTION_SCHEDULED`` as a bool (see that key)."""
    return _flag("PROMPT_LOG_RETENTION_SCHEDULED")


def checkpoint_enabled() -> bool:
    """``CHECKPOINT_ENABLED`` as a bool (see that key)."""
    return _flag("CHECKPOINT_ENABLED")


def pyannoteai_exclusive() -> bool:
    """``PYANNOTEAI_EXCLUSIVE`` as a bool (see that key).

    This one is env-readable on purpose (it shapes a request, it does not
    decide a trust question), which is exactly why it needs the accessor:
    ``PYANNOTEAI_EXCLUSIVE=false`` in the environment arrives as the
    string ``"false"`` and ``bool("false")`` is True — the operator would
    get the opposite of what they asked for.
    """
    return _flag("PYANNOTEAI_EXCLUSIVE")


__all__ = [
    "NO_ENV",
    "agent_settings",
    "checkpoint_enabled",
    "prompt_log_retention_scheduled",
    "pyannoteai_exclusive",
    "stt_download_allow_any_host",
]
