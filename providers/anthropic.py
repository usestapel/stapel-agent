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

    #: Accepted ``thinking`` values, mapped to the wire ``thinking.type``.
    #: ``"disabled"`` turns the model's thinking off; ``"adaptive"`` lets
    #: the model decide (what the Messages API does by default on models
    #: that think by default). Thinking and the answer share ``max_tokens``,
    #: so a caller that measured quality with thinking off must be able to
    #: keep it off.
    _THINKING_WIRE = {"disabled": "disabled", "adaptive": "adaptive"}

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
    ) -> ProviderResult:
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
        model = resolve_model(client, model, agent_settings.ANTHROPIC_BASE_URL)
        if images:
            # Vision: image content blocks first, the text prompt last —
            # the Anthropic-recommended ordering.
            content: list | str = [_image_block(img) for img in images]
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

            kwargs["output_config"] = {
                "format": {"type": "json_schema", "schema": to_strict_subset(schema)}
            }
        if thinking is not None:
            # The service only forwards this kwarg when the caller
            # requested a value, so an unknown spelling is a caller bug:
            # the service's own gate rejected every other unknown field,
            # and silently falling back to the SDK default on "it looked
            # like a typo" is the trap this field was added to avoid.
            try:
                wire = self._THINKING_WIRE[thinking]
            except KeyError as exc:
                raise ProviderError(
                    f"thinking={thinking!r} is not one of 'disabled' / "
                    "'adaptive' — Anthropic accepts those two",
                    provider=self.name, reason="input",
                ) from exc
            kwargs["thinking"] = {"type": wire}
        try:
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
