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

from ..conf import agent_settings
from .base import (
    LlmProvider,
    ProviderError,
    ProviderResult,
    RetryableProviderError,
    status_error,
)


class AnthropicProvider(LlmProvider):
    name = "anthropic"
    supports_images = True
    supports_max_tokens = True
    supports_schema = True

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
            kwargs["output_config"] = {
                "format": {"type": "json_schema", "schema": schema}
            }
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
        return ProviderResult(
            text=text,
            input_tokens=getattr(usage, "input_tokens", 0) or 0,
            output_tokens=getattr(usage, "output_tokens", 0) or 0,
            cache_read_tokens=getattr(usage, "cache_read_input_tokens", 0) or 0,
            cache_write_tokens=getattr(usage, "cache_creation_input_tokens", 0) or 0,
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
