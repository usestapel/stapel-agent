"""Anthropic SDK provider (the default).

Requires the optional ``anthropic`` extra (``pip install
stapel-agent[anthropic]``) and one credential: ``ANTHROPIC_API_KEY`` (sent as
``x-api-key``) or ``ANTHROPIC_AUTH_TOKEN`` (a Claude subscription OAuth token
``sk-ant-oat01-…``, sent as ``Authorization: Bearer`` with the
``anthropic-beta: oauth-2025-04-20`` header — what an Anthropic-compatible
proxy in front of a subscription expects). ``ANTHROPIC_BASE_URL`` points the
client at such a proxy. The token wins when both are set.
Everything is read lazily at call time — an unconfigured host fails with a
clear ProviderError on first use, never at import.
"""
from __future__ import annotations

import logging

from django.core.cache import cache

from .. import claude_models
from ..conf import agent_settings
from .base import (
    LlmProvider,
    ProviderError,
    ProviderResult,
    RetryableProviderError,
    status_error,
)


logger = logging.getLogger(__name__)

#: Family aliases a model name may use instead of an exact id; each resolves
#: to the newest model of that family the endpoint lists. The value is the
#: last-known id, used when the list is unreachable or has no such family.
FAMILY_FALLBACKS = {
    "haiku": "claude-haiku-5-5",
    "sonnet": "claude-sonnet-5-5",
    "opus": "claude-opus-5-5",
}
#: A failed lookup is remembered this long (seconds) so an unreachable or
#: rate-limited endpoint is not asked again on every call.
_FAILURE_TTL = 600
#: The anthropic SDK refuses a non-streaming request whose ``max_tokens`` is
#: over this (its 10-minute rule at 128K output tokens an hour; the docs'
#: "Long requests" table, and the SDK source of 0.125.0 and 2.25.0). Above it
#: the call streams and collects the final message (0.45.0).
STREAMING_ABOVE_MAX_TOKENS = 21_333


def _family(model: str) -> str | None:
    name = (model or "").strip().lower()
    if name.startswith("claude-"):
        name = name[len("claude-"):]
    return name if name in FAMILY_FALLBACKS else None


def resolve_model(client, model: str, base_url: str = "") -> str:
    """Map a family alias (``haiku``, ``claude-sonnet`` …) to the newest
    model of that family; any other name passes through unchanged.

    Never raises: a models-list failure yields the built-in last-known id.
    """
    family = _family(model)
    if family is None:
        return model
    key = f"stapel_agent:anthropic_family:{family}:{base_url}"
    hit = cache.get(key)
    if hit:
        return hit
    ttl = int(agent_settings.ANTHROPIC_MODEL_ALIAS_TTL)
    resolved, found = FAMILY_FALLBACKS[family], False
    try:
        best = None
        for item in client.models.list(limit=1000):
            mid = getattr(item, "id", "") or ""
            if not mid.startswith(f"claude-{family}"):
                continue
            rank = (str(getattr(item, "created_at", "") or ""), mid)
            if best is None or rank > best[0]:
                best = (rank, mid)
        if best:
            resolved, found = best[1], True
    except Exception as exc:  # non-fatal: the list is a convenience
        logger.warning("anthropic models list failed (%s); using %s", exc, resolved)
    cache.set(key, resolved, ttl if found else _FAILURE_TTL)
    return resolved


class AnthropicProvider(LlmProvider):
    name = "anthropic"
    supports_images = True
    supports_max_tokens = True
    supports_schema = True
    supports_thinking = True
    #: 0.44.0: ``user_content_blocks`` goes on the wire as the user turn's
    #: content array, ``cache_control`` and all (prompt caching).
    supports_content_blocks = True
    #: 0.45.0: ``effort`` goes on the wire as ``output_config.effort``.
    supports_effort = True

    #: Accepted ``thinking`` values. What each one becomes on the wire depends
    #: on the model (:func:`claude_models.wire_thinking`): ``"disabled"`` turns
    #: thinking off where the model allows it (Sonnet 5.5 takes
    #: ``"between_tools"`` instead), ``"adaptive"`` lets the model decide, and
    #: ``"between_tools"`` is the Sonnet 5.5 value itself. Thinking and the
    #: answer share ``max_tokens``, so a caller that measured quality with
    #: thinking off must be able to keep it off.
    _THINKING_VALUES = frozenset({"disabled", "adaptive", "between_tools"})

    @classmethod
    def configuration_error(cls) -> str | None:
        # Same two conditions complete() raises on, asked ahead of time.
        if not (agent_settings.ANTHROPIC_API_KEY or agent_settings.ANTHROPIC_AUTH_TOKEN):
            return (
                "ANTHROPIC_API_KEY is empty — set "
                "STAPEL_AGENT['ANTHROPIC_API_KEY'] (or the env var), "
                "or ANTHROPIC_AUTH_TOKEN for a subscription OAuth token"
            )
        try:
            import anthropic  # noqa: F401
        except ImportError:
            return "the 'anthropic' package is not installed (pip install stapel-agent[anthropic])"
        return None

    def complete(
        self,
        *,
        prompt: str,
        model: str,
        system_prompt: str | None = None,
        images: list | None = None,
        max_tokens: int | None = None,
        schema: dict | None = None,
        thinking: str | None = None,
        user_content_blocks: list | None = None,
        effort: str | None = None,
    ) -> ProviderResult:
        # The request's own shape is checked before any credential or SDK:
        # a malformed request is refused the same way on every deployment.
        # 0.45.0: the thinking and effort values, and the combinations the
        # model table says the API answers 400, are refused here too, before
        # any network call.
        if thinking is not None and thinking not in self._THINKING_VALUES:
            raise ProviderError(
                f"thinking={thinking!r} is not one of 'disabled' / 'adaptive' / "
                "'between_tools' — Anthropic accepts those three",
                provider=self.name, reason="input",
            )
        if effort is not None and effort not in claude_models.EFFORT_LEVELS:
            raise ProviderError(
                f"effort={effort!r} is not one of "
                + " / ".join(repr(level) for level in claude_models.EFFORT_LEVELS),
                provider=self.name, reason="input",
            )
        max_out = int(max_tokens or agent_settings.MAX_TOKENS)
        _refuse_before_network(model, thinking=thinking, effort=effort, max_tokens=max_out)
        blocks = None
        if user_content_blocks:
            if images:
                raise ProviderError(
                    "images and user_content_blocks are mutually exclusive",
                    provider=self.name, reason="input",
                )
            if prompt:
                raise ProviderError(
                    "prompt and user_content_blocks are mutually exclusive — "
                    "the blocks ARE the user turn",
                    provider=self.name, reason="input",
                )
            blocks = _text_blocks(user_content_blocks)
        api_key = agent_settings.ANTHROPIC_API_KEY
        auth_token = agent_settings.ANTHROPIC_AUTH_TOKEN
        if not (api_key or auth_token):
            raise ProviderError(
                "Anthropic API key not configured — set "
                "STAPEL_AGENT['ANTHROPIC_API_KEY'] (or the ANTHROPIC_API_KEY "
                "env var), or ANTHROPIC_AUTH_TOKEN for a subscription OAuth "
                "token, or pick another provider"
            )
        try:
            import anthropic
        except ImportError as exc:
            raise ProviderError(
                "the 'anthropic' package is not installed — "
                "pip install stapel-agent[anthropic]"
            ) from exc

        client = anthropic.Anthropic(**_client_kwargs(api_key, auth_token))
        requested = model
        model = resolve_model(client, model, agent_settings.ANTHROPIC_BASE_URL)
        if model != requested:
            # A family alias: the checks read the id it resolved to.
            _refuse_before_network(model, thinking=thinking, effort=effort, max_tokens=max_out)
        if blocks is not None:
            # Prompt caching: the caller's blocks are the content array, so a
            # block's cache_control marks the end of a cacheable prefix
            # (tools -> system -> messages, up to and including that block).
            content: list | str = blocks
        elif images:
            # Vision: image content blocks first, the text prompt last —
            # the Anthropic-recommended ordering.
            content = [_image_block(img) for img in images]
            content.append({"type": "text", "text": prompt})
        else:
            content = prompt
        kwargs = {
            "model": model,
            "max_tokens": int(max_tokens or agent_settings.MAX_TOKENS),
            "messages": [{"role": "user", "content": content}],
        }
        if system_prompt:
            kwargs["system"] = system_prompt
        output_config: dict = {}
        if schema:
            # Constrained decoding: the model cannot emit anything the
            # schema forbids. `output_config.format` is the current
            # parameter — the older top-level `output_format` is
            # deprecated API-wide.
            #
            # The endpoint refuses an object without an explicit
            # `additionalProperties: false` (pydantic omits it unless the
            # model forbids extras), and the numeric/string constraint
            # keywords; core's strict-subset transform fixes both. The
            # response is still validated against the caller's real model.
            from stapel_core.schema_strict import to_strict_subset

            output_config["format"] = {
                "type": "json_schema", "schema": to_strict_subset(schema),
            }
        if effort is not None:
            # 0.45.0: ``output_config.effort``, beside ``format`` when both are
            # sent. Omitted means the field is not on the wire at all.
            output_config["effort"] = effort
        if output_config:
            kwargs["output_config"] = output_config
        if thinking is not None:
            # The value this model takes to turn thinking off, or ``adaptive``
            # (Sonnet 5.5: ``disabled`` is sent as ``between_tools``). Any
            # combination the model cannot take was refused above.
            kwargs["thinking"] = {
                "type": claude_models.wire_thinking(model, thinking)
            }
        try:
            if int(kwargs["max_tokens"]) > STREAMING_ABOVE_MAX_TOKENS:
                # 0.45.0: the SDK refuses this as a plain request. Stream it and
                # collect the final message, which is the same Message object
                # the plain request returns (text, usage and stop_reason).
                with client.messages.stream(**kwargs) as stream:
                    message = stream.get_final_message()
            else:
                message = client.messages.create(**kwargs)
        except Exception as exc:
            # The SDK's exceptions carry the HTTP status, which is the
            # whole input the taxonomy needs; an SDK that does not is
            # classified by its message alone (an empty status reads as
            # "the provider did not answer" — retryable, never the
            # customer's prompt).
            status = getattr(exc, "status_code", None)
            body = getattr(exc, "message", None) or str(exc)
            if isinstance(status, int):
                raise status_error(
                    status, body, provider=self.name, label="Anthropic"
                ) from exc
            raise RetryableProviderError(
                str(exc), provider=self.name, reason="unavailable"
            ) from exc

        text = "".join(
            block.text
            for block in message.content
            if getattr(block, "type", "") == "text"
        )
        usage = getattr(message, "usage", None)
        stop_reason = getattr(message, "stop_reason", None)
        return ProviderResult(
            text=text,
            input_tokens=getattr(usage, "input_tokens", 0) or 0,
            output_tokens=getattr(usage, "output_tokens", 0) or 0,
            cache_read_tokens=getattr(usage, "cache_read_input_tokens", 0) or 0,
            cache_write_tokens=getattr(usage, "cache_creation_input_tokens", 0) or 0,
            stop_reason=stop_reason if isinstance(stop_reason, str) else None,
        )


#: Header that makes the API accept a subscription OAuth bearer token.
OAUTH_BETA = "oauth-2025-04-20"


def _client_kwargs(api_key: str, auth_token: str) -> dict:
    """Constructor kwargs for the one client every path (text, vision,
    schema) goes through."""
    if auth_token:
        kwargs: dict = {
            "auth_token": auth_token,
            "default_headers": {"anthropic-beta": OAUTH_BETA},
        }
    else:
        kwargs = {"api_key": api_key}
    base_url = agent_settings.ANTHROPIC_BASE_URL
    if base_url:
        kwargs["base_url"] = base_url
    return kwargs


def _refuse_before_network(model: str, *, thinking, effort, max_tokens) -> None:
    """Raise the input failure for a combination the model table says the API
    answers with 400 (0.45.0). Nothing has been sent when this raises."""
    why = claude_models.refusal(
        model, thinking=thinking, effort=effort, max_tokens=max_tokens
    )
    if why is not None:
        raise ProviderError(why, provider="anthropic", reason="input")


#: What a caller-made block may carry. Anything else (an image block, a
#: ``citations`` key, a ``ttl`` the API does not list) is refused here rather
#: than sent: the vendor's 400 would arrive after a network round trip and
#: name a field the caller never knew this package forwarded.
_BLOCK_KEYS = frozenset({"type", "text", "cache_control"})
_CACHE_CONTROL_KEYS = frozenset({"type", "ttl"})
_CACHE_TTLS = frozenset({"5m", "1h"})


def _text_blocks(blocks) -> list[dict]:
    """Checked copies of ``user_content_blocks``, in order.

    A new dict per block (and per ``cache_control``) so nothing the SDK or a
    retry does to the request can reach the caller's objects. The errors name
    the index and the key, never the text: a block is customer content.
    """
    from collections.abc import Mapping

    def refuse(message: str):
        return ProviderError(message, provider="anthropic", reason="input")

    if not isinstance(blocks, (list, tuple)):
        raise refuse("user_content_blocks must be a list of text blocks")
    out: list[dict] = []
    for i, block in enumerate(blocks):
        if not isinstance(block, Mapping):
            raise refuse(f"user_content_blocks[{i}] is not an object")
        unknown = sorted(set(block) - _BLOCK_KEYS)
        if unknown:
            raise refuse(f"user_content_blocks[{i}] has unsupported keys {unknown}")
        if block.get("type") != "text":
            raise refuse(f"user_content_blocks[{i}].type must be 'text'")
        if not isinstance(block.get("text"), str):
            raise refuse(f"user_content_blocks[{i}].text must be a string")
        copy = {"type": "text", "text": block["text"]}
        marker = block.get("cache_control")
        if marker is not None:
            if (
                not isinstance(marker, Mapping)
                or marker.get("type") != "ephemeral"
                or set(marker) - _CACHE_CONTROL_KEYS
                or ("ttl" in marker and marker["ttl"] not in _CACHE_TTLS)
            ):
                raise refuse(
                    f"user_content_blocks[{i}].cache_control must be "
                    "{'type': 'ephemeral'} with an optional ttl '5m' or '1h'"
                )
            copy["cache_control"] = dict(marker)
        out.append(copy)
    return out


def _image_block(img) -> dict:
    """Map an ``ImageRef`` to an Anthropic image content block."""
    if img.url:
        return {"type": "image", "source": {"type": "url", "url": img.url}}
    return {
        "type": "image",
        "source": {
            "type": "base64",
            "media_type": img.mime,
            "data": img.as_base64(),
        },
    }


__all__ = ["AnthropicProvider"]
