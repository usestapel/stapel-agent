"""0.45.0 R5: every Claude row of ``pricing.py`` against the pricing page,
https://platform.claude.com/docs/en/about-claude/pricing (Model pricing,
Cache hits, Long context; read 2027-01-02 from the page's .md form). The
numbers below are the page's; a row that drifts fails here by name."""
import pytest

from stapel_agent import pricing

#: model id -> (base input $/MTok, output $/MTok, cache-hit multiplier or
#: None for the standard 0.1x). Page rows: "Model pricing" and the footnotes.
PAGE = {
    # Fable 5.2: $8 / $40; cache hit $0.20 (footnote 1: 0.025x).
    "claude-fable-5-2": (8.0, 40.0, 0.025),
    # Mythos 5.2: the same row as Fable 5.2.
    "claude-mythos-5-2": (8.0, 40.0, 0.025),
    # Opus 5.6: $4 / $20; cache hit $0.20 (footnote 2: 0.05x).
    "claude-opus-5-6": (4.0, 20.0, 0.05),
    # Sonnet 5.6: $2 / $10; cache hit $0.10 (footnote 2: 0.05x).
    "claude-sonnet-5-6": (2.0, 10.0, 0.05),
    # Sonnet 5.5: $2 / $10; cache hit $0.10 (footnote 2: 0.05x).
    "claude-sonnet-5-5": (2.0, 10.0, 0.05),
    # Opus 5.5: $4 / $20; cache hit $0.20 (footnote 2: 0.05x).
    "claude-opus-5-5": (4.0, 20.0, 0.05),
    # Fable 5.1 and Mythos 5.1: $10 / $50; cache hit $0.25 (footnote 1: 0.025x).
    "claude-fable-5-1": (10.0, 50.0, 0.025),
    "claude-mythos-5-1": (10.0, 50.0, 0.025),
    # Fable 5 and Mythos 5: $10 / $50; cache hit $1 (standard 0.1x).
    "claude-fable-5": (10.0, 50.0, None),
    "claude-mythos-5": (10.0, 50.0, None),
    # Opus 5: $5 / $25; cache hit $0.50 (standard 0.1x).
    "claude-opus-5": (5.0, 25.0, None),
    "claude-opus-4-8": (5.0, 25.0, None),
    "claude-opus-4-7": (5.0, 25.0, None),
    "claude-opus-4-6": (5.0, 25.0, None),
    "claude-opus-4-5": (5.0, 25.0, None),
    # Sonnet 5: $2 / $10 (the $2/$10 standard price, footnote 3); cache $0.20.
    "claude-sonnet-5": (2.0, 10.0, None),
    # Sonnet 4.6 and Sonnet 4.5: $3 / $15; cache $0.30.
    "claude-sonnet-4-6": (3.0, 15.0, None),
    "claude-sonnet-4-5": (3.0, 15.0, None),
    # Haiku 4.5: $1 / $5; cache $0.10.
    "claude-haiku-4-5": (1.0, 5.0, None),
}


@pytest.mark.parametrize("mid", sorted(PAGE))
def test_row_matches_the_pricing_page(mid):
    base_in, base_out, multiplier = PAGE[mid]
    row = pricing.PRICES_USD_PER_MTOK[mid]
    assert row["input"] == base_in, mid
    assert row["output"] == base_out, mid
    assert row.get("cache_read_multiplier") == multiplier, mid


def test_haiku_5_5_is_priced_by_prompt_length_as_the_page_says():
    # Page: up to 100,000 prompt tokens $0.10 / $0.50; over 100,000 $0.50 / $2.50.
    row = pricing.PRICES_USD_PER_MTOK["claude-haiku-5-5"]
    assert (row["input"], row["output"]) == (0.10, 0.50)
    assert row["long_context"] == {"above": 100_000, "input": 0.50, "output": 2.50}


def test_cache_write_and_read_multipliers_are_the_page_standard():
    assert pricing.CACHE_WRITE_MULTIPLIER == 1.25   # 5-minute write
    assert pricing.CACHE_READ_MULTIPLIER == 0.1     # standard read


def test_fable_5_2_cache_hit_costs_the_page_price():
    # Page: a cache hit on Fable 5.2 is $0.20 per million tokens.
    cost = pricing.estimate_cost("claude-fable-5-2", 0, 0, cache_read_tokens=1_000_000)
    assert cost == pytest.approx(0.20)
