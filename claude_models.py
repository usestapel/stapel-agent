"""The Claude models this library knows, and what each one accepts.

One row per model id. Every fact was read 2027-01-02 (UTC) from the vendor's
pages, in their Markdown form or in the full docs index at
https://platform.claude.com/llms-full.txt:

- https://platform.claude.com/docs/en/models/overview - the "All models"
  table (context window, max output tokens) and the "Latest models" table
  (the four newest models, their default effort and thinking mode).
- https://platform.claude.com/docs/en/build-with-claude/thinking/reference/configuration
  section "Thinking types by model" - which ``thinking`` types each model
  accepts: ``adaptive``, ``disabled``, ``between_tools``. "At ``high`` or
  lower" there means the request works at low, medium and high effort and is
  answered 400 at xhigh and max.
- https://platform.claude.com/docs/en/build-with-claude/effort - the five
  levels, "Models that support max and xhigh", the default level ("medium"
  for Opus 5.6, Opus 5.5, Sonnet 5.6 and Haiku 5.5, "high" for every other
  model that takes effort), and the list of models that take effort.
- https://platform.claude.com/docs/en/build-with-claude/thinking/reference/configuration
  section "Long requests" - the SDK refuses a non-streaming request whose
  ``max_tokens`` is over 21,333 (the anthropic SDK's own rule, 0.125.0 and
  2.25.0, checked in the SDK source).
- https://platform.claude.com/docs/en/about-claude/models/model-ids-and-versions
  (the 4.5 models have the aliases ``claude-haiku-4-5`` and ``claude-opus-4-5``,
  each pointing at its dated snapshot), https://platform.claude.com/docs/en/models/haiku-4-5/overview
  and https://platform.claude.com/docs/en/models/opus-4-5/overview (the
  "Claude API alias" row, and the same context, output, thinking and default
  effort as the snapshot), and https://platform.claude.com/docs/en/models/mythos-5-2/overview
  (its "Default effort" and "Thinking" rows), all read 2027-01-02.
- Prices are not here: ``pricing.py`` holds them, from
  https://platform.claude.com/docs/en/about-claude/pricing.

A row marked ``verified=False`` was not read on those pages: the retired
Claude Sonnet 4.5. Its max-output limit is checked; its thinking and effort
fields are not, and its id is passed to the API as given. An alias may point
at a newer snapshot later; the aliases' facts are those of the snapshot the
page named on 2027-01-02.

Nothing here makes a network call. ``refusal`` answers the question "would
the API answer this request 400?" for the combinations the pages name, so
the library can say so before it sends anything.
"""
from __future__ import annotations

from dataclasses import dataclass

#: The five effort levels (effort page, "Effort levels").
EFFORT_LEVELS = ("low", "medium", "high", "xhigh", "max")

#: The ``thinking.type`` values the library sends. ``enabled`` (extended
#: thinking with a token budget) is deprecated and not sent.
THINKING_VALUES = ("disabled", "adaptive", "between_tools")

#: Effort levels the answer is refused above, with thinking off on the rows
#: that say "at high or lower".
_ABOVE_HIGH = frozenset({"xhigh", "max"})

_ALL_FIVE = frozenset(EFFORT_LEVELS)
_NO_XHIGH = frozenset({"low", "medium", "high", "max"})  # Opus 4.6, Sonnet 4.6
_OPUS_45 = frozenset({"low", "medium", "high"})
_M = 1_000_000
_K200 = 200_000


@dataclass(frozen=True)
class ClaudeModel:
    """One model id, and what the docs say it accepts (module docstring)."""

    id: str
    context_window: int | None
    max_output_tokens: int | None
    verified: bool = False
    #: Accepts ``thinking: {"type": "adaptive"}``.
    adaptive: bool = False
    #: The wire ``thinking.type`` that turns thinking off: "disabled",
    #: "between_tools", or None when thinking cannot be turned off at all.
    thinking_off: str | None = None
    #: Highest effort that the thinking-off request is answered at; None
    #: means no limit ("at high or lower" sets "high").
    thinking_off_max_effort: str | None = None
    #: Effort levels accepted; empty when the model does not take effort.
    effort_levels: frozenset = frozenset()
    default_effort: str | None = None
    #: Retired on the Claude API (still on some cloud platforms).
    retired: bool = False


MODELS: tuple[ClaudeModel, ...] = (
    # Fable and Mythos 5.x: adaptive thinking is always on, so it cannot be
    # turned off (thinking-types table: disabled is a 400 at every effort).
    ClaudeModel("claude-fable-5-2", _M, 128_000, verified=True, adaptive=True,
                effort_levels=_ALL_FIVE, default_effort="high"),
    ClaudeModel("claude-mythos-5-2", _M, 128_000, verified=True, adaptive=True,
                effort_levels=_ALL_FIVE, default_effort="high"),
    ClaudeModel("claude-fable-5-1", _M, 128_000, verified=True, adaptive=True,
                effort_levels=_ALL_FIVE, default_effort="high"),
    ClaudeModel("claude-mythos-5-1", _M, 128_000, verified=True, adaptive=True,
                effort_levels=_ALL_FIVE, default_effort="high"),
    ClaudeModel("claude-fable-5", _M, 128_000, verified=True, adaptive=True,
                effort_levels=_ALL_FIVE, default_effort="high"),
    ClaudeModel("claude-mythos-5", _M, 128_000, verified=True, adaptive=True,
                effort_levels=_ALL_FIVE, default_effort="high"),
    # Opus 5.x.
    ClaudeModel("claude-opus-5-6", _M, 128_000, verified=True, adaptive=True,
                effort_levels=_ALL_FIVE, default_effort="medium"),
    ClaudeModel("claude-opus-5-5", _M, 128_000, verified=True, adaptive=True,
                effort_levels=_ALL_FIVE, default_effort="medium"),
    ClaudeModel("claude-opus-5", _M, 128_000, verified=True, adaptive=True,
                thinking_off="disabled", thinking_off_max_effort="high",
                effort_levels=_ALL_FIVE, default_effort="high"),
    ClaudeModel("claude-opus-4-8", _M, 128_000, verified=True, adaptive=True,
                thinking_off="disabled", effort_levels=_ALL_FIVE, default_effort="high"),
    ClaudeModel("claude-opus-4-7", _M, 128_000, verified=True, adaptive=True,
                thinking_off="disabled", effort_levels=_ALL_FIVE, default_effort="high"),
    ClaudeModel("claude-opus-4-6", _M, 128_000, verified=True, adaptive=True,
                thinking_off="disabled", effort_levels=_NO_XHIGH, default_effort="high"),
    ClaudeModel("claude-opus-4-5-20251101", _K200, 64_000, verified=True,
                adaptive=False, thinking_off="disabled", effort_levels=_OPUS_45,
                default_effort="high"),
    # Alias of the snapshot above: the Opus 4.5 overview's "Claude API alias" row.
    ClaudeModel("claude-opus-4-5", _K200, 64_000, verified=True, adaptive=False,
                thinking_off="disabled", effort_levels=_OPUS_45, default_effort="high"),
    # Sonnet.
    ClaudeModel("claude-sonnet-5-6", _M, 128_000, verified=True, adaptive=True,
                effort_levels=_ALL_FIVE, default_effort="medium"),
    ClaudeModel("claude-sonnet-5-5", _M, 128_000, verified=True, adaptive=True,
                thinking_off="between_tools", thinking_off_max_effort="high",
                effort_levels=_ALL_FIVE, default_effort="high"),
    ClaudeModel("claude-sonnet-5", _M, 128_000, verified=True, adaptive=True,
                thinking_off="disabled", effort_levels=_ALL_FIVE, default_effort="high"),
    ClaudeModel("claude-sonnet-4-6", _M, 128_000, verified=True, adaptive=True,
                thinking_off="disabled", effort_levels=_NO_XHIGH, default_effort="high"),
    # Retired on the Claude API (Bedrock only): the overview gives its context
    # and max output; its thinking and effort were not read, so not verified.
    ClaudeModel("claude-sonnet-4-5", _K200, 64_000, retired=True),
    # Haiku.
    ClaudeModel("claude-haiku-5-5", _M, 128_000, verified=True, adaptive=True,
                thinking_off="disabled", thinking_off_max_effort="high",
                effort_levels=_ALL_FIVE, default_effort="medium"),
    ClaudeModel("claude-haiku-4-5-20251001", _K200, 64_000, verified=True,
                adaptive=False, thinking_off="disabled", effort_levels=frozenset()),
    # Alias of the snapshot above: the Haiku 4.5 overview's "Claude API alias" row.
    ClaudeModel("claude-haiku-4-5", _K200, 64_000, verified=True, adaptive=False,
                thinking_off="disabled", effort_levels=frozenset()),
)

_BY_ID = {row.id: row for row in MODELS}

#: Every id a caller may pass as ``model`` besides the four sizes.
EXACT_IDS: tuple[str, ...] = tuple(row.id for row in MODELS)


def find(model_id: str) -> ClaudeModel | None:
    """The row for an exact id, or None for an id outside the table."""
    return _BY_ID.get(model_id)


def _off_wire(row: ClaudeModel, thinking: str) -> str | None:
    """The wire value that turns thinking off on ``row`` for the caller's
    ``thinking``, or None when that row cannot turn thinking off that way."""
    if row.thinking_off is None:
        return None
    if thinking == "between_tools":
        return "between_tools" if row.thinking_off == "between_tools" else None
    return row.thinking_off  # the caller asked for "disabled"


def refusal(model_id: str, *, thinking: str | None = None,
            effort: str | None = None, max_tokens: int | None = None) -> str | None:
    """Why the API would answer this request with 400, or None.

    Checked before any network call. The message names the model. An id
    outside the table, and a row that is not verified, get no check except
    the max-output limit: the API decides for them.
    """
    row = find(model_id)
    if row is None:
        return None
    if max_tokens is not None and row.max_output_tokens is not None:
        if int(max_tokens) > row.max_output_tokens:
            return (f"max_tokens {int(max_tokens)} is over the output limit of "
                    f"{row.id} ({row.max_output_tokens} tokens)")
    if not row.verified:
        return None
    if thinking == "adaptive" and not row.adaptive:
        return (f"{row.id} does not accept thinking 'adaptive' (the API answers 400); "
                "send no thinking field, or use another model")
    if thinking in ("disabled", "between_tools"):
        wire = _off_wire(row, thinking)
        if wire is None and thinking == "between_tools":
            return (f"thinking 'between_tools' is accepted only by claude-sonnet-5-5, "
                    f"not by {row.id}")
        if wire is None:
            return (f"{row.id} cannot turn thinking off: its adaptive thinking is always "
                    "on, and thinking 'disabled' is answered 400 at every effort level; "
                    "use thinking 'adaptive' with a lower effort")
        if row.thinking_off_max_effort and effort in _ABOVE_HIGH:
            return (f"thinking {thinking!r} on {row.id} is sent as {wire!r}, which works "
                    f"at 'high' effort or lower; at effort {effort!r} use thinking 'adaptive'")
    if effort is not None:
        if not row.effort_levels:
            return (f"{row.id} does not take output_config.effort (the effort page lists "
                    "the models that do)")
        if effort not in row.effort_levels:
            accepted = ", ".join(level for level in EFFORT_LEVELS if level in row.effort_levels)
            return f"effort {effort!r} is not accepted by {row.id}; it takes {accepted}"
    return None


def wire_thinking(model_id: str, thinking: str | None) -> str | None:
    """The ``thinking.type`` to send for the caller's ``thinking``.

    ``disabled`` becomes the value the model takes to turn thinking off (for
    Sonnet 5.5, ``between_tools``). Call :func:`refusal` first: a value this
    function cannot map is returned unchanged and the API answers it.
    """
    if thinking is None:
        return None
    row = find(model_id)
    if row is None or not row.verified or thinking == "adaptive":
        return thinking
    wire = _off_wire(row, thinking)
    return wire if wire is not None else thinking


__all__ = [
    "ClaudeModel",
    "EFFORT_LEVELS",
    "EXACT_IDS",
    "MODELS",
    "THINKING_VALUES",
    "find",
    "refusal",
    "wire_thinking",
]
