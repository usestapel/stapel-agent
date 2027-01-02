"""0.45.0 R2, R3 and R4: the Claude model table and the request checks that
read it. The facts are the platform.claude.com pages read 2027-01-02 (see the
SOURCES comment in ``stapel_agent/claude_models.py``). Pure table tests: no
network, no API key."""
import pytest

from stapel_agent import pricing

#: The non-retired rows of the "All models" table of the models overview
#: (https://platform.claude.com/docs/en/models/overview, read 2027-01-02).
#: Haiku 4.5 and Opus 4.5 are listed under their dated snapshot ids.
CURRENT_IDS = (
    "claude-fable-5-2", "claude-mythos-5-2", "claude-opus-5-6", "claude-sonnet-5-6",
    "claude-haiku-5-5", "claude-fable-5-1", "claude-mythos-5-1", "claude-fable-5",
    "claude-mythos-5", "claude-opus-5-5", "claude-opus-5", "claude-opus-4-8",
    "claude-opus-4-7", "claude-opus-4-6", "claude-opus-4-5-20251101",
    "claude-sonnet-5-5", "claude-sonnet-5", "claude-sonnet-4-6",
    "claude-haiku-4-5-20251001",
)

ALL_FIVE = frozenset({"low", "medium", "high", "xhigh", "max"})


def _row(model_id):
    from stapel_agent.claude_models import find

    row = find(model_id)
    assert row is not None, model_id
    return row


class TestTableCoverage:
    """R3: every model the library prices or the overview lists is in the table."""

    def test_every_current_model_of_the_overview_is_in_the_table(self):
        from stapel_agent.claude_models import find

        assert [mid for mid in CURRENT_IDS if find(mid) is None] == []

    def test_every_claude_row_of_the_pricing_table_is_in_the_table(self):
        from stapel_agent.claude_models import find

        missing = [
            mid for mid in pricing.PRICES_USD_PER_MTOK
            if mid.startswith("claude-") and find(mid) is None
        ]
        assert missing == []

    @pytest.mark.parametrize("mid,context,output", [
        ("claude-fable-5-2", 1_000_000, 128_000),
        ("claude-opus-5-6", 1_000_000, 128_000),
        ("claude-sonnet-5-6", 1_000_000, 128_000),
        ("claude-haiku-5-5", 1_000_000, 128_000),
        ("claude-sonnet-4-6", 1_000_000, 128_000),
        ("claude-opus-4-5-20251101", 200_000, 64_000),
        ("claude-haiku-4-5-20251001", 200_000, 64_000),
    ])
    def test_context_window_and_max_output_match_the_overview(self, mid, context, output):
        row = _row(mid)
        assert (row.context_window, row.max_output_tokens) == (context, output)


class TestThinkingOffByModel:
    """R2: the thinking-types table (thinking/reference/configuration, read 2027-01-02)."""

    @pytest.mark.parametrize("mid", [
        "claude-fable-5-2", "claude-mythos-5-2", "claude-opus-5-6", "claude-sonnet-5-6",
        "claude-opus-5-5", "claude-fable-5-1", "claude-mythos-5-1", "claude-fable-5",
        "claude-mythos-5",
    ])
    def test_models_that_cannot_turn_thinking_off(self, mid):
        assert _row(mid).thinking_off is None

    def test_sonnet_5_5_turns_thinking_off_with_between_tools_at_high_or_lower(self):
        row = _row("claude-sonnet-5-5")
        assert (row.thinking_off, row.thinking_off_max_effort) == ("between_tools", "high")

    @pytest.mark.parametrize("mid", ["claude-haiku-5-5", "claude-opus-5"])
    def test_haiku_5_5_and_opus_5_take_disabled_at_high_or_lower(self, mid):
        row = _row(mid)
        assert (row.thinking_off, row.thinking_off_max_effort) == ("disabled", "high")

    @pytest.mark.parametrize("mid", [
        "claude-sonnet-5", "claude-opus-4-8", "claude-opus-4-7", "claude-opus-4-6",
        "claude-sonnet-4-6", "claude-opus-4-5-20251101", "claude-haiku-4-5-20251001",
    ])
    def test_older_models_take_disabled_without_an_effort_limit(self, mid):
        row = _row(mid)
        assert (row.thinking_off, row.thinking_off_max_effort) == ("disabled", None)

    @pytest.mark.parametrize("mid,adaptive", [
        ("claude-opus-4-5-20251101", False),
        ("claude-haiku-4-5-20251001", False),
        ("claude-opus-4-7", True),
        ("claude-sonnet-5-5", True),
    ])
    def test_adaptive_thinking_is_accepted_except_on_opus_4_5_and_haiku_4_5(self, mid, adaptive):
        assert _row(mid).adaptive is adaptive


class TestEffortLevels:
    """R1: the effort page (build-with-claude/effort, read 2027-01-02)."""

    @pytest.mark.parametrize("mid", [
        "claude-fable-5-2", "claude-opus-5-6", "claude-sonnet-5-6", "claude-haiku-5-5",
        "claude-opus-5", "claude-sonnet-5-5", "claude-sonnet-5", "claude-opus-4-8",
        "claude-opus-4-7",
    ])
    def test_all_five_levels(self, mid):
        assert _row(mid).effort_levels == ALL_FIVE

    @pytest.mark.parametrize("mid", ["claude-opus-4-6", "claude-sonnet-4-6"])
    def test_max_but_not_xhigh(self, mid):
        assert _row(mid).effort_levels == frozenset({"low", "medium", "high", "max"})

    def test_opus_4_5_takes_low_medium_and_high(self):
        assert _row("claude-opus-4-5-20251101").effort_levels == frozenset({"low", "medium", "high"})

    def test_haiku_4_5_takes_no_effort_at_all(self):
        assert _row("claude-haiku-4-5-20251001").effort_levels == frozenset()

    @pytest.mark.parametrize("mid,default", [
        ("claude-opus-5-6", "medium"),
        ("claude-sonnet-5-6", "medium"),
        ("claude-haiku-5-5", "medium"),
        ("claude-opus-5-5", "medium"),
        ("claude-fable-5-2", "high"),
        ("claude-mythos-5-2", "high"),
        ("claude-sonnet-5-5", "high"),
        ("claude-opus-5", "high"),
    ])
    def test_default_effort(self, mid, default):
        assert _row(mid).default_effort == default


class TestAliasesAndRetired:
    """The two 4.5 aliases are documented on their own pages (read 2027-01-02)
    and carry the facts of their snapshot; the retired Sonnet 4.5 is not verified."""

    @pytest.mark.parametrize("alias,snapshot", [
        ("claude-haiku-4-5", "claude-haiku-4-5-20251001"),
        ("claude-opus-4-5", "claude-opus-4-5-20251101"),
    ])
    def test_alias_has_the_facts_of_its_snapshot(self, alias, snapshot):
        import dataclasses

        alias_row, snapshot_row = _row(alias), _row(snapshot)
        assert alias_row.verified is True
        assert dataclasses.replace(alias_row, id=snapshot) == snapshot_row

    def test_retired_sonnet_4_5_is_not_verified_and_keeps_its_limits(self):
        row = _row("claude-sonnet-4-5")
        assert row.retired is True and row.verified is False
        assert (row.context_window, row.max_output_tokens) == (200_000, 64_000)


class TestRequestChecks:
    """R1 and R2: combinations the docs answer with 400 are refused before the
    network, and the refusal names the model."""

    @pytest.mark.parametrize("mid,thinking,effort,max_tokens", [
        ("claude-fable-5-2", "disabled", None, None),
        ("claude-opus-5-6", "disabled", "low", None),
        ("claude-sonnet-5-5", "between_tools", "xhigh", None),
        ("claude-sonnet-5-5", "disabled", "max", None),
        ("claude-haiku-5-5", "disabled", "xhigh", None),
        ("claude-opus-5", "disabled", "max", None),
        ("claude-sonnet-5", "between_tools", "low", None),
        ("claude-opus-4-6", None, "xhigh", None),
        ("claude-opus-4-5-20251101", None, "max", None),
        ("claude-opus-4-5-20251101", "adaptive", None, None),
        ("claude-haiku-4-5-20251001", None, "low", None),
        ("claude-haiku-4-5-20251001", None, None, 64_001),
        ("claude-fable-5-2", None, None, 128_001),
    ])
    def test_refused_combinations_name_the_model(self, mid, thinking, effort, max_tokens):
        from stapel_agent.claude_models import refusal

        reason = refusal(mid, thinking=thinking, effort=effort, max_tokens=max_tokens)
        assert reason is not None
        assert mid in reason

    @pytest.mark.parametrize("mid,thinking,effort,max_tokens", [
        ("claude-sonnet-5-5", "disabled", "low", None),
        ("claude-sonnet-5-5", "between_tools", "high", None),
        ("claude-haiku-5-5", "disabled", "high", None),
        ("claude-opus-4-6", None, "max", None),
        ("claude-haiku-4-5-20251001", None, None, 64_000),
        ("claude-opus-9", "disabled", "max", 999_999),
        ("claude-sonnet-4-5", "disabled", "xhigh", 64_000),
    ])
    def test_accepted_combinations_and_unknown_ids_pass_through(self, mid, thinking, effort, max_tokens):
        from stapel_agent.claude_models import refusal

        assert refusal(mid, thinking=thinking, effort=effort, max_tokens=max_tokens) is None


class TestWireValue:
    """R2: the library sends the wire value the model accepts."""

    @pytest.mark.parametrize("mid,thinking,wire", [
        ("claude-sonnet-5-5", "disabled", "between_tools"),
        ("claude-sonnet-5-5", "between_tools", "between_tools"),
        ("claude-opus-4-7", "disabled", "disabled"),
        ("claude-haiku-5-5", "disabled", "disabled"),
        ("claude-fable-5-2", "adaptive", "adaptive"),
        ("claude-opus-9", "disabled", "disabled"),
    ])
    def test_wire_value(self, mid, thinking, wire):
        from stapel_agent.claude_models import wire_thinking

        assert wire_thinking(mid, thinking) == wire
