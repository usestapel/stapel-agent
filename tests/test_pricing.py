"""What a call cost — and the two ways the obvious count is wrong.

Both failure modes here are silent and directional: one under-reports spend,
the other invents it. Neither raises, and both end up in a total someone acts
on.
"""

import pytest

from stapel_agent.pricing import (
    CACHE_READ_MULTIPLIER,
    CACHE_WRITE_MULTIPLIER,
    PRICES_USD_PER_MTOK,
    USD_PER_TICK,
    billed_output_tokens,
    cost_fields,
    estimate_cost,
    is_priced,
)


class TestTable:
    def test_every_price_has_both_directions(self):
        for model, prices in PRICES_USD_PER_MTOK.items():
            assert set(prices) - {"long_context", "cache_read_multiplier"} == {
                "input", "output"
            }, model
            assert prices["input"] > 0 and prices["output"] > 0, model
            multiplier = prices.get("cache_read_multiplier")
            if multiplier is not None:
                # An exception to the standard 0.1x is a DISCOUNT on it.
                assert 0 < multiplier < CACHE_READ_MULTIPLIER, model
            tier = prices.get("long_context")
            if tier is not None:
                assert set(tier) == {"above", "input", "output"}, model
                assert tier["input"] >= prices["input"], model
                assert tier["output"] >= prices["output"], model

    def test_output_is_never_cheaper_than_input(self):
        """Not a law of nature, but true of every rate card seen so far.

        If it ever flips, that is worth noticing deliberately rather than
        discovering as a wrong invoice.
        """
        for model, prices in PRICES_USD_PER_MTOK.items():
            assert prices["output"] >= prices["input"], model


class TestTheCardsThatWereMissing:
    """A model absent from the table costs 0.0 and gets summed as free.

    Every entry here was reachable from a running deployment while unpriced
    — the top of the range most of all, where one silent month is real
    money.
    """

    @pytest.mark.parametrize(
        "model,expected",
        [
            ("claude-opus-5", (5.0, 25.0)),
            ("claude-opus-4-8", (5.0, 25.0)),
            ("claude-opus-4-7", (5.0, 25.0)),
            ("claude-opus-4-6", (5.0, 25.0)),
            ("claude-opus-4-5", (5.0, 25.0)),
            ("claude-fable-5", (10.0, 50.0)),
            ("claude-mythos-5", (10.0, 50.0)),
            ("claude-sonnet-5", (2.0, 10.0)),
            ("claude-haiku-4-5", (1.0, 5.0)),
            # Studio's ladder rungs: haiku 5.5 metered as unpriced (no card).
            ("claude-haiku-5-5", (0.1, 0.5)),
            ("claude-sonnet-5-5", (2.0, 10.0)),
            ("claude-opus-5-5", (4.0, 20.0)),
            ("claude-fable-5-1", (10.0, 50.0)),
            ("claude-mythos-5-1", (10.0, 50.0)),
            # The models a live client fleet was actually calling while the
            # table had never heard of them: all three ladder rungs pointed
            # at gpt-5.2 through the openai-compat provider, so
            # every composer call — vision draft, category descent,
            # characteristic filling — logged cost_basis=unpriced.
            ("gpt-5.2", (1.75, 14.0)),
            ("gpt-5.2-pro", (21.0, 168.0)),
        ],
    )
    def test_verified_against_the_published_list(self, model, expected):
        prices = PRICES_USD_PER_MTOK[model]
        assert (prices["input"], prices["output"]) == expected

    def test_the_default_large_model_is_priced(self):
        """``conf.MODELS['large']`` shipping unpriced is the exact shape of
        the defect: the most expensive route, estimated at nothing."""
        from stapel_agent.conf import agent_settings

        for size in ("small", "medium", "large", "xlarge"):
            assert is_priced(agent_settings.defaults["MODELS"][size]), size


class TestSonnet5IntroductoryPricing:
    """The scheduled increase that isn't.

    Sonnet 5 launched at an introductory $2/$10 "through 31 Aug 2026", with
    $3/$15 booked for 1 September. That increase was CANCELLED — the
    21 Aug 2026 price list says $2/$10 "is now the standard price". So the
    right mechanism here is no mechanism: a date-aware entry that flipped to
    $3/$15 would make every row computed after August wrong, which is the
    opposite of what an effective-date pair was wanted for.
    """

    def test_the_intro_price_is_the_standard_price(self):
        assert PRICES_USD_PER_MTOK["claude-sonnet-5"] == {"input": 2.0, "output": 10.0}

    def test_the_estimate_does_not_move_with_the_calendar(self):
        """Locked deliberately: nothing in this module reads a clock, so
        1 September needs no release and produces no surprise."""
        import inspect

        import stapel_agent.pricing as pricing

        source = inspect.getsource(pricing)
        for clock in ("datetime", "date.today", "time.time", "timezone.now"):
            assert clock not in source, (
                f"pricing.py grew a clock ({clock}) — a rate card that "
                "changes by itself must be justified by a scheduled price "
                "change that is actually happening"
            )

    def test_a_september_call_costs_what_an_august_call_costs(self):
        before = estimate_cost("claude-sonnet-5", 1_000_000, 1_000_000)
        assert before == pytest.approx(12.0)


class TestEstimate:
    def test_a_million_of_each(self):
        assert estimate_cost("claude-sonnet-5", 1_000_000, 1_000_000) == pytest.approx(12.0)

    def test_dated_snapshot_suffix_resolves_to_the_base_alias(self):
        """Providers hand back `claude-haiku-4-5-20251001`; the table keys the base."""
        assert estimate_cost("claude-haiku-4-5-20251001", 1_000_000, 0) == pytest.approx(1.0)

    def test_a_hyphenated_snapshot_suffix_also_resolves(self):
        """OpenAI dates its snapshots ``-YYYY-MM-DD``, not ``-YYYYMMDD``.

        The published id for the model this fleet calls is
        ``gpt-5.2-2025-12-11``. A normalizer that only knows Anthropic's
        spelling prices the base alias and leaves every snapshot id
        unpriced — the same blindness, one string away.
        """
        assert estimate_cost("gpt-5.2-2025-12-11", 1_000_000, 0) == pytest.approx(1.75)
        assert is_priced("gpt-5.2-2025-12-11")

    def test_a_non_date_suffix_is_not_stripped(self):
        """Only a date is a snapshot. A normalizer greedy enough to eat any
        trailing segment would make one model's price answer for another's,
        which is a fabricated cost with extra steps."""
        assert not is_priced("gpt-5.2-turbo")
        assert not is_priced("claude-sonnet-5-cheap")

    def test_an_unknown_model_costs_zero_and_says_so(self, caplog):
        """A fabricated price does not stay isolated — it gets summed."""
        assert estimate_cost("no-such-model", 1_000, 1_000) == 0.0
        assert not is_priced("no-such-model")

    def test_free_and_unknown_are_distinguishable(self):
        """0.0 means both, and only one of them is good news."""
        assert is_priced("claude-sonnet-5")
        assert not is_priced("no-such-model")


class TestReasoningTokens:
    """The measured finding: providers disagree about what completion counts.

    xAI's completion count EXCLUDES reasoning; OpenAI-style providers include
    it. Estimating from completion alone under-counts every xAI run — and
    adding reasoning unconditionally over-counts everywhere else by the same
    amount.
    """

    def test_xai_adds_reasoning(self):
        assert billed_output_tokens("xai", 500, 200) == 700

    def test_openai_style_does_not_double_count(self):
        assert billed_output_tokens("openai-compat", 500, 200) == 500

    def test_the_difference_reaches_the_cost(self):
        xai = cost_fields(
            model="grok-4.5", provider="xai",
            input_tokens=0, output_tokens=1_000_000, thinking_tokens=1_000_000,
        )
        other = cost_fields(
            model="grok-4.5", provider="openai-compat",
            input_tokens=0, output_tokens=1_000_000, thinking_tokens=1_000_000,
        )
        assert xai["cost_usd"] == pytest.approx(12.0)
        assert other["cost_usd"] == pytest.approx(6.0)


class TestCostBasis:
    def test_a_reported_charge_beats_an_estimate(self):
        """An estimate that silently replaces a known figure is how a ledger
        drifts from an invoice."""
        fields = cost_fields(
            model="grok-4.5", provider="xai",
            input_tokens=1_000_000, output_tokens=1_000_000,
            cost_in_usd_ticks=50_000_000_000,
        )
        assert fields["cost_basis"] == "provider_ticks"
        assert fields["cost_usd"] == pytest.approx(50_000_000_000 * USD_PER_TICK)

    def test_the_table_is_used_when_nothing_was_reported(self):
        fields = cost_fields(
            model="claude-sonnet-5", provider="anthropic",
            input_tokens=1_000_000, output_tokens=0,
        )
        assert fields["cost_basis"] == "pricing_estimate"
        assert fields["cost_usd"] == pytest.approx(2.0)

    def test_unknown_is_reported_as_unknown_not_as_free(self):
        fields = cost_fields(
            model="no-such-model", provider="anthropic",
            input_tokens=1_000, output_tokens=1_000,
        )
        assert fields["cost_basis"] == "unpriced"
        assert fields["cost_usd"] == 0.0

    def test_a_boolean_is_not_a_tick_count(self):
        """`True` is an int in Python, and it would silently become $0.0000001."""
        fields = cost_fields(
            model="claude-sonnet-5", provider="anthropic",
            input_tokens=1_000_000, output_tokens=0, cost_in_usd_ticks=True,
        )
        assert fields["cost_basis"] == "pricing_estimate"


class TestTheDeploymentsOwnModelsAreChecked:
    """W018: the table being right is worth nothing if this deployment
    calls something that is not in it.

    ``test_the_default_large_model_is_priced`` above guards the SHIPPED
    ladder and passed all along, while a live client fleet pointed all
    three rungs at ``gpt-5.2`` through ``OPENAI_COMPAT_MODELS`` and logged
    every composer call — vision draft, category descent, characteristic
    filling — with ``cost_basis=unpriced``. Nine hundred rows, one warning
    line per row in a worker's log, and metering that could not cost the
    feature at all. The gate was green about the wrong models.

    So the check resolves the models THIS deployment will actually call,
    through the same ``resolve_model`` seam ``complete()`` uses, and says
    so at ``manage.py check`` time — before the first call, not once per
    call.
    """

    def _run(self):
        from stapel_agent.checks import check_configured_models_are_priced

        return check_configured_models_are_priced(app_configs=None)

    def _ids(self):
        return [issue.id for issue in self._run()]

    def test_the_shipped_ladder_is_clean(self, settings):
        settings.STAPEL_AGENT = {}
        assert self._ids() == []

    def test_an_unpriced_configured_model_warns(self, settings):
        settings.STAPEL_AGENT = {
            "MODELS": {"small": "no-such-model-9", "medium": "claude-sonnet-5"},
        }
        assert self._ids() == ["stapel_agent.W018"]

    def test_the_warning_names_the_model_and_the_rung(self, settings):
        """A warning that says "some model is unpriced" sends the reader
        looking; this one hands over the string to paste into the table."""
        settings.STAPEL_AGENT = {
            "MODELS": {"small": "no-such-model-9", "medium": "claude-sonnet-5"},
        }
        message = self._run()[0].msg
        assert "no-such-model-9" in message
        assert "small" in message
        assert "claude-sonnet-5" not in message

    def test_it_is_a_warning_not_an_error(self, settings):
        """A deployment may not care what its calls cost, and a provider
        that reports its own charge never lands on the table at all."""
        from django.core import checks as django_checks

        settings.STAPEL_AGENT = {"MODELS": {"small": "no-such-model-9"}}
        assert self._run()[0].level == django_checks.WARNING

    def test_the_hint_names_the_table_to_edit(self, settings):
        settings.STAPEL_AGENT = {"MODELS": {"small": "no-such-model-9"}}
        hint = self._run()[0].hint
        assert "PRICES_USD_PER_MTOK" in hint
        assert "cost_basis=unpriced" in hint

    def test_the_openai_compat_overlay_is_what_gets_checked(self, settings):
        """The exact live shape: the Anthropic ladder underneath is fully
        priced, and every rung is overridden to a model the table has never
        heard of. Reading MODELS alone reports all clear."""
        settings.STAPEL_AGENT = {
            "DEFAULT_PROVIDER": "openai-compat",
            "OPENAI_COMPAT_BASE_URL": "https://api.openai.com/v1",
            "MODELS": {
                "small": "claude-haiku-4-5-20251001",
                "medium": "claude-sonnet-5",
                "large": "claude-opus-5",
            },
            "OPENAI_COMPAT_MODELS": {
                "small": "no-such-model-9",
                "medium": "no-such-model-9",
                "large": "no-such-model-9",
            },
        }
        issues = self._run()
        assert [i.id for i in issues] == ["stapel_agent.W018"]
        assert "no-such-model-9" in issues[0].msg

    def test_the_overlay_that_this_fleet_now_ships_is_priced(self, settings):
        """gpt-5.2 on all three rungs — the client fleet's stand .env, the
        configuration that produced the unpriced rows."""
        settings.STAPEL_AGENT = {
            "DEFAULT_PROVIDER": "openai-compat",
            "OPENAI_COMPAT_BASE_URL": "https://api.openai.com/v1",
            "OPENAI_COMPAT_MODELS": {
                "small": "gpt-5.2",
                "medium": "gpt-5.2",
                "large": "gpt-5.2",
            },
        }
        assert self._ids() == []

    def test_an_unknown_default_provider_is_left_to_E001(self, settings):
        """Two findings for one typo is noise; E001 already names it, and
        this check cannot resolve models without a provider."""
        settings.STAPEL_AGENT = {"DEFAULT_PROVIDER": "nope"}
        assert self._ids() == []

    def test_a_provider_that_explodes_on_construction_does_not_break_check(
        self, settings
    ):
        """PROVIDERS is an open extension point: a host-registered class may
        raise anything at all from its constructor. A system check that goes
        down with it blocks the very deploy it was added to inform — and the
        broken provider is already W001/W002/W016's finding, not this one's."""

        class Exploding:
            def __init__(self):
                raise RuntimeError("no credentials, and I am rude about it")

        settings.STAPEL_AGENT = {
            "DEFAULT_PROVIDER": "boom",
            "PROVIDERS": {"boom": Exploding},
            "MODELS": {"small": "no-such-model-9"},
        }
        assert self._ids() == []

    def test_it_is_registered(self):
        from django.core.checks.registry import registry

        from stapel_agent.checks import check_configured_models_are_priced

        assert check_configured_models_are_priced in registry.registered_checks

    def test_a_client_fleet_on_openrouter_with_known_skus_is_clean(self, settings):
        """The exact live shape this closes: a host points OPENAI_COMPAT_
        BASE_URL at OpenRouter and OPENAI_COMPAT_MODELS at the vendor-
        prefixed ids — now priced verbatim, so W018 is silent."""
        settings.STAPEL_AGENT = {
            "DEFAULT_PROVIDER": "openai-compat",
            "OPENAI_COMPAT_BASE_URL": "https://openrouter.ai/api/v1",
            "OPENAI_COMPAT_MODELS": {
                "small": "x-ai/grok-4.20",
                "medium": "x-ai/grok-4.5",
                "large": "x-ai/grok-4.6",
            },
        }
        assert self._ids() == []

    def test_an_unpriced_openrouter_sku_still_warns(self, settings):
        settings.STAPEL_AGENT = {
            "DEFAULT_PROVIDER": "openai-compat",
            "OPENAI_COMPAT_BASE_URL": "https://openrouter.ai/api/v1",
            "OPENAI_COMPAT_MODELS": {"small": "x-ai/grok-9000-nonexistent"},
        }
        assert self._ids() == ["stapel_agent.W018"]

    def test_the_warning_names_the_provider_and_base_url(self, settings):
        """A warning that only names the model sends the reader hunting for
        which endpoint it was even calling."""
        settings.STAPEL_AGENT = {
            "DEFAULT_PROVIDER": "openai-compat",
            "OPENAI_COMPAT_BASE_URL": "https://openrouter.ai/api/v1",
            "OPENAI_COMPAT_MODELS": {"small": "x-ai/grok-9000-nonexistent"},
        }
        message = self._run()[0].msg
        assert "openai-compat" in message
        assert "https://openrouter.ai/api/v1" in message

    def test_a_completion_prices_overlay_satisfies_it(self, settings):
        """The host-declared rate card (COMPLETION_PRICES) is the intended
        fix for a model nothing else prices — same shape as EMBEDDING_PRICES
        satisfying its half of this check."""
        settings.STAPEL_AGENT = {
            "MODELS": {"small": "no-such-model-9"},
            "COMPLETION_PRICES": {"no-such-model-9": {"input": 1.0, "output": 2.0}},
        }
        assert self._ids() == []


class TestOpenRouterSKUs:
    """OpenRouter-namespaced xAI rows — verified live 21 Sep 2026 against
    https://openrouter.ai/api/v1/models (no key needed), converted from
    USD-per-token to USD-per-MTok. Kept as separate entries from the bare
    "grok-*" rows above (xAI's own direct-API prices) even where the number
    happens to match: OpenRouter is a distinct billing product."""

    @pytest.mark.parametrize(
        "model,expected",
        [
            ("x-ai/grok-4.20", (1.25, 2.5)),
            ("x-ai/grok-4.5", (2.0, 6.0)),
            ("x-ai/grok-4.6", (2.0, 6.0)),
            ("x-ai/grok-4.3", (1.25, 2.5)),
        ],
    )
    def test_verified_against_the_openrouter_catalog(self, model, expected):
        prices = PRICES_USD_PER_MTOK[model]
        assert (prices["input"], prices["output"]) == expected

    def test_verbatim_match_needs_no_aggregator_base_url(self):
        """The full id IS the product on any endpoint that sends it
        literally — no base_url required to find it."""
        assert is_priced("x-ai/grok-4.20")
        assert estimate_cost("x-ai/grok-4.20", 1_000_000, 1_000_000) == pytest.approx(3.75)


class TestAggregatorNormalization:
    """A vendor-prefixed model id only strips its prefix on a KNOWN
    aggregator endpoint (OpenRouter) — the client-fleet fix this closes: a
    host now routes text-LLM calls through OpenRouter with ids like
    "x-ai/grok-4.20", and the same literal string on a direct endpoint must
    NOT resolve to the same product.
    """

    OPENROUTER = "https://openrouter.ai/api/v1"
    DIRECT = "https://api.example.test/v1"

    def test_unmatched_aggregator_prefix_stays_unpriced(self):
        """A future OpenRouter SKU this table has not been taught yet, and
        whose bare form the table ALSO does not know, stays unpriced rather
        than guessing — no different from an id this table never saw."""
        assert is_priced("x-ai/grok-4.5-fast", base_url=self.OPENROUTER) is False
        assert estimate_cost(
            "x-ai/grok-4.5-fast", 1_000_000, 0, base_url=self.OPENROUTER
        ) == 0.0

    def test_prefixed_id_on_a_direct_endpoint_stays_verbatim(self):
        """No aggregator base_url -> no prefix strip. A direct endpoint that
        happens to use a slash-prefixed id is either priced verbatim
        (if the exact string is a known SKU) or unpriced — never silently
        reassigned to the bare vendor name's price."""
        assert is_priced("openai/gpt-5.2", base_url=self.DIRECT) is False
        assert estimate_cost("openai/gpt-5.2", 1_000_000, 0, base_url=self.DIRECT) == 0.0

    def test_prefixed_id_on_a_direct_endpoint_with_no_base_url_also_stays_verbatim(self):
        """The common case: base_url not passed at all (a fixed-endpoint
        backend). Same guarantee as an explicit direct base_url."""
        assert is_priced("openai/gpt-5.2") is False

    def test_bare_openai_prefix_strips_only_on_openrouter(self):
        """"openai/gpt-5.2" bare-strips to "gpt-5.2", which IS priced — but
        only when the endpoint is the aggregator that namespaces it that
        way."""
        assert is_priced("openai/gpt-5.2", base_url=self.OPENROUTER) is True
        assert estimate_cost(
            "openai/gpt-5.2", 1_000_000, 0, base_url=self.OPENROUTER
        ) == pytest.approx(1.75)

    def test_date_suffix_still_strips_on_any_endpoint(self):
        """The date-suffix strip predates the aggregator gate and must stay
        unconditional — a provider's own dated snapshot is on any endpoint."""
        assert is_priced("gpt-5.2-2025-12-11", base_url=self.DIRECT)
        assert is_priced("gpt-5.2-2025-12-11")


class TestCompletionPricesOverlay:
    """STAPEL_AGENT['COMPLETION_PRICES'] — the host overlay, merged over and
    winning over the shipped table (same semantics as EMBEDDING_PRICES)."""

    def test_host_override_wins_over_the_shipped_table(self):
        assert estimate_cost(
            "claude-sonnet-5", 1_000_000, 0,
            extra_prices={"claude-sonnet-5": {"input": 999.0, "output": 999.0}},
        ) == pytest.approx(999.0)

    def test_host_can_price_a_model_the_shipped_table_never_heard_of(self):
        assert not is_priced("acme-mini")
        assert is_priced(
            "acme-mini", extra_prices={"acme-mini": {"input": 1.0, "output": 2.0}}
        )

    def test_the_overlay_participates_in_normalization_too(self):
        """A host override for the bare alias still answers for that
        model's dated snapshot / aggregator-prefixed id, the same way the
        shipped table does."""
        extra = {"acme-mini": {"input": 1.0, "output": 3.0}}
        assert estimate_cost(
            "acme-mini-2026-01-01", 1_000_000, 0, extra_prices=extra
        ) == pytest.approx(1.0)

    def test_cost_fields_threads_extra_prices_through(self):
        fields = cost_fields(
            model="acme-mini", provider="openai-compat",
            input_tokens=1_000_000, output_tokens=0,
            extra_prices={"acme-mini": {"input": 4.0, "output": 8.0}},
        )
        assert fields["cost_basis"] == "pricing_estimate"
        assert fields["cost_usd"] == pytest.approx(4.0)


class TestEmbeddingRateCards:
    """Embeddings bill input tokens only, and a self-hosted one may bill
    nothing at all — which has to be sayable.

    The completion table cannot answer here: its rows are
    ``{"input", "output"}`` and every estimate multiplies both, while an
    embeddings call has no output tokens to multiply. So this is a second
    table with a different shape, landing in the same two columns.
    """

    @pytest.mark.parametrize(
        "model,expected",
        [
            ("text-embedding-3-small", 0.02),
            ("text-embedding-3-large", 0.13),
            ("text-embedding-ada-002", 0.10),
        ],
    )
    def test_verified_against_the_published_list(self, model, expected):
        from stapel_agent.pricing import EMBEDDING_PRICES_USD_PER_MTOK

        assert EMBEDDING_PRICES_USD_PER_MTOK[model] == expected

    def test_the_shipped_default_embedding_model_is_priced(self):
        from stapel_agent.conf import agent_settings
        from stapel_agent.pricing import embedding_price

        default = agent_settings.defaults["EMBEDDINGS_MODEL"]
        assert embedding_price(default) is not None

    def test_a_known_model_costs_its_rate(self):
        from stapel_agent.pricing import embedding_cost_fields

        fields = embedding_cost_fields(
            model="text-embedding-3-small", input_tokens=1_000_000
        )
        assert fields["cost_usd"] == pytest.approx(0.02)
        assert fields["cost_basis"] == "pricing_estimate"

    def test_an_unknown_model_is_unknown_not_free(self):
        """The whole defect this closes, in one assertion: NULL is "we do
        not know", 0.00 is "we know, and it was nothing". A table miss must
        produce the first, never the second."""
        from stapel_agent.pricing import embedding_cost_fields

        fields = embedding_cost_fields(model="mystery-embedder", input_tokens=5_000)
        assert fields["cost_usd"] is None
        assert fields["cost_basis"] == "unpriced"

    def test_no_usage_reported_is_unpriced_even_for_a_known_model(self):
        """A rate with nothing to multiply is not a cost. The billable
        quantity being absent is the same finding as the rate being absent."""
        from stapel_agent.pricing import embedding_cost_fields

        fields = embedding_cost_fields(
            model="text-embedding-3-small", input_tokens=None
        )
        assert fields["cost_usd"] is None
        assert fields["cost_basis"] == "unpriced"

    def test_a_declared_zero_is_free_and_says_so(self):
        """A host that runs its own embedder is not billed per query, and
        that is a FACT about the endpoint, not an absence of information.
        Declaring it 0.0 must read as priced-at-nothing — cost 0.00 with a
        real basis — so it can be told apart from a model nobody costed."""
        from stapel_agent.pricing import embedding_cost_fields

        fields = embedding_cost_fields(
            model="sentence-transformers/LaBSE",
            input_tokens=10_000,
            extra_prices={"sentence-transformers/LaBSE": 0.0},
        )
        assert fields["cost_usd"] == 0.0
        assert fields["cost_basis"] == "pricing_estimate"

    def test_free_and_unknown_are_not_the_same_row(self):
        from stapel_agent.pricing import embedding_cost_fields

        free = embedding_cost_fields(
            model="local", input_tokens=10_000, extra_prices={"local": 0.0}
        )
        unknown = embedding_cost_fields(model="local", input_tokens=10_000)
        assert (free["cost_usd"], free["cost_basis"]) == (0.0, "pricing_estimate")
        assert (unknown["cost_usd"], unknown["cost_basis"]) == (None, "unpriced")

    def test_a_host_overlay_can_override_a_published_price(self):
        """Negotiated rates exist. The overlay wins over the shipped table."""
        from stapel_agent.pricing import embedding_price

        assert embedding_price(
            "text-embedding-3-small", {"text-embedding-3-small": 0.005}
        ) == 0.005


class TestW018SeesTheEmbeddingSurfaceToo:
    """The composer's vector matching runs through embeddings, and a check
    that only looks at completion models is green about half the spend.

    Same question as the completion half, asked of the other surface: what
    will THIS settings file call, and does anything price it?
    """

    def _run(self):
        from stapel_agent.checks import check_configured_models_are_priced

        return check_configured_models_are_priced(app_configs=None)

    def _ids(self):
        return [issue.id for issue in self._run()]

    def test_the_shipped_embedding_default_is_clean(self, settings):
        settings.STAPEL_AGENT = {}
        assert self._ids() == []

    def test_an_uncarded_embedding_model_warns(self, settings):
        settings.STAPEL_AGENT = {"EMBEDDINGS_MODEL": "bge-m3"}
        issues = self._run()
        assert [i.id for i in issues] == ["stapel_agent.W018"]
        assert "bge-m3" in issues[0].msg

    def test_the_warning_says_which_surface(self, settings):
        """"Unpriced model" sends the reader to the wrong table if it does
        not say which one."""
        settings.STAPEL_AGENT = {"EMBEDDINGS_MODEL": "bge-m3"}
        issue = self._run()[0]
        assert "embedding" in issue.msg.lower()
        assert "EMBEDDING_PRICES" in issue.hint

    def test_a_host_declared_zero_satisfies_it(self, settings):
        """The self-hosted case must be able to go green by DECLARING the
        price, not by being ignored."""
        settings.STAPEL_AGENT = {
            "EMBEDDINGS_MODEL": "sentence-transformers/LaBSE",
            "EMBEDDING_PRICES": {"sentence-transformers/LaBSE": 0.0},
        }
        assert self._ids() == []

    def test_both_surfaces_report_in_one_finding(self, settings):
        settings.STAPEL_AGENT = {
            "MODELS": {"small": "no-such-model-9"},
            "EMBEDDINGS_MODEL": "bge-m3",
        }
        issues = self._run()
        assert len(issues) == 1
        assert "no-such-model-9" in issues[0].msg
        assert "bge-m3" in issues[0].msg

    def test_a_masked_embedding_registry_is_not_warned_about(self, settings):
        """A deployment that removed every embedding adapter has no
        embeddings surface to be blind about."""
        settings.STAPEL_AGENT = {
            "EMBEDDINGS_MODEL": "bge-m3",
            "EMBEDDING_PROVIDERS": {
                "openai-embeddings": None,
                "embeddings-http": None,
            },
        }
        assert self._ids() == []


class TestHaiku55LongContextTier:
    """Haiku 5.5 bills the whole request at $0.50/$2.50 once the prompt
    exceeds 100K input tokens; a flat $0.10/$0.50 would under-count 5x."""

    def test_short_prompt_bills_the_base_rate(self):
        assert estimate_cost("claude-haiku-5-5", 100_000, 10_000) == pytest.approx(0.015)

    def test_long_prompt_bills_the_whole_request_at_the_long_rate(self):
        assert estimate_cost("claude-haiku-5-5", 100_001, 10_000) == pytest.approx(
            (100_001 * 0.5 + 10_000 * 2.5) / 1_000_000)

    def test_cost_fields_price_haiku_55(self):
        out = cost_fields(model="claude-haiku-5-5", provider="anthropic",
                          input_tokens=1_000, output_tokens=1_000)
        assert out["cost_basis"] == "pricing_estimate"
        assert out["cost_usd"] == pytest.approx(0.0006)


class TestPromptCacheTokens:
    """0.44.0: cache writes and reads are billed ON TOP of the uncached
    ``input_tokens`` (the Messages API's accounting). Numbers from the
    prompt-caching price table, fetched 2026-12-31:
    https://platform.claude.com/docs/en/build-with-claude/prompt-caching.md
    """

    def test_the_published_multipliers(self):
        assert CACHE_WRITE_MULTIPLIER == 1.25
        assert CACHE_READ_MULTIPLIER == 0.1

    def test_no_cache_tokens_costs_what_it_always_did(self):
        assert estimate_cost("claude-sonnet-5", 1_000_000, 1_000_000) == pytest.approx(12.0)
        assert estimate_cost(
            "claude-sonnet-5", 1_000_000, 1_000_000,
            cache_read_tokens=0, cache_write_tokens=0,
        ) == pytest.approx(12.0)

    @pytest.mark.parametrize(
        "model, write_per_mtok, read_per_mtok",
        [
            # (model, 5m cache write $/MTok, cache hit $/MTok) as published.
            ("claude-sonnet-5", 2.50, 0.20),
            ("claude-sonnet-5-5", 2.50, 0.10),
            ("claude-opus-5-5", 5.00, 0.20),
            ("claude-opus-5", 6.25, 0.50),
            ("claude-fable-5-1", 12.50, 0.25),
            ("claude-mythos-5-1", 12.50, 0.25),
            ("claude-fable-5", 12.50, 1.00),
            ("claude-haiku-4-5", 1.25, 0.10),
            # A million cached tokens is a prompt over 100K: the long tier.
            ("claude-haiku-5-5", 0.625, 0.05),
        ],
    )
    def test_a_million_written_or_read_costs_the_published_price(
        self, model, write_per_mtok, read_per_mtok
    ):
        assert estimate_cost(model, 0, 0, cache_write_tokens=1_000_000) == pytest.approx(
            write_per_mtok)
        assert estimate_cost(model, 0, 0, cache_read_tokens=1_000_000) == pytest.approx(
            read_per_mtok)

    def test_the_check_press_that_motivated_it(self):
        """Seven calls on one 49,180-token transcript, Sonnet 5: one write, six
        reads, a few hundred uncached question tokens each. The ledger used to
        price the six reads and the write at $0 - only input_tokens counted."""
        prefix, question, answer = 49_180, 300, 60
        first = estimate_cost("claude-sonnet-5", question, answer,
                              cache_write_tokens=prefix)
        rest = estimate_cost("claude-sonnet-5", question, answer,
                             cache_read_tokens=prefix)
        assert first == pytest.approx((300 * 2 + 49_180 * 2.5 + 60 * 10) / 1e6)
        assert rest == pytest.approx((300 * 2 + 49_180 * 0.2 + 60 * 10) / 1e6)
        uncached_seven = 7 * estimate_cost("claude-sonnet-5", prefix + question, answer)
        assert first + 6 * rest < 0.35 * uncached_seven

    def test_a_long_prompt_tier_counts_the_cached_part(self):
        """Haiku 5.5's 100K tier is chosen by the WHOLE prompt: "cache reads and
        cache writes count toward a request's prompt length"."""
        cost = estimate_cost("claude-haiku-5-5", 1_000, 100,
                             cache_read_tokens=150_000)
        assert cost == pytest.approx((1_000 * 0.5 + 150_000 * 0.05 + 100 * 2.5) / 1e6)
        short = estimate_cost("claude-haiku-5-5", 1_000, 100, cache_read_tokens=50_000)
        assert short == pytest.approx((1_000 * 0.1 + 50_000 * 0.01 + 100 * 0.5) / 1e6)

    def test_cost_fields_threads_the_cache_tokens(self):
        out = cost_fields(model="claude-sonnet-5", provider="anthropic",
                          input_tokens=100, output_tokens=10,
                          cache_read_tokens=1_000, cache_write_tokens=2_000)
        assert out["cost_basis"] == "pricing_estimate"
        assert out["cost_usd"] == pytest.approx(
            (100 * 2 + 2_000 * 2.5 + 1_000 * 0.2 + 10 * 10) / 1e6)

    def test_a_reported_charge_still_wins(self):
        out = cost_fields(model="claude-sonnet-5", provider="xai",
                          input_tokens=100, output_tokens=10,
                          cache_write_tokens=2_000, cost_in_usd_ticks=10_000)
        assert out["cost_basis"] == "provider_ticks"
        assert out["cost_usd"] == pytest.approx(10_000 * USD_PER_TICK)

    def test_a_host_overlay_row_may_declare_its_read_rate(self):
        extra = {"my-claude": {"input": 1.0, "output": 1.0, "cache_read_multiplier": 0.05}}
        assert estimate_cost("my-claude", 0, 0, cache_read_tokens=1_000_000,
                             extra_prices=extra) == pytest.approx(0.05)

    def test_an_unknown_model_with_cache_tokens_is_still_unknown(self):
        assert estimate_cost("no-such-model", 0, 0, cache_write_tokens=1_000) == 0.0
        assert cost_fields(model="no-such-model", provider="anthropic",
                           input_tokens=0, output_tokens=0,
                           cache_write_tokens=1_000)["cost_basis"] == "unpriced"
