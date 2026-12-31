"""OpenAI-compatible ``/chat/completions`` provider.

One provider covers the whole OpenAI-flavoured portfolio: OpenAI itself,
DeepSeek, MiMo, GLM, Kimi — anything speaking the chat-completions dialect.
Configure ``OPENAI_COMPAT_BASE_URL`` / ``OPENAI_COMPAT_API_KEY`` and
(optionally) a per-size model map ``OPENAI_COMPAT_MODELS``.
"""
from __future__ import annotations

import requests

from ..conf import agent_settings
from .base import (
    LlmProvider,
    ProviderError,
    ProviderResult,
    ProviderTimeout,
    RetryableProviderError,
    status_error,
)


# The token ceiling is spelled two ways across OpenAI-dialect endpoints:
# `max_tokens` (the original, still what most compatible hosts accept) and
# `max_completion_tokens` (OpenAI's own reasoning-era models reject the
# former with HTTP 400). A setting, not sniffing: the endpoint's dialect is
# a deployment fact, and guessing it from the model name is how a renamed
# model breaks production.
_MAX_TOKENS_PARAMS = frozenset({"max_tokens", "max_completion_tokens"})


class OpenAICompatProvider(LlmProvider):
    name = "openai-compat"
    supports_images = True
    supports_max_tokens = True
    supports_schema = True

    # WHICH settings this registration reads. Declared, so a deployment
    # that needs a SECOND OpenAI-dialect endpoint — the fallback for when
    # the first is out of credits — registers a subclass that names its
    # own keys instead of forking this adapter or juggling settings at
    # call time. Exactly the pattern the STT side uses for a second tier
    # of one provider.
    #
    # A subclass overriding these must also add them to the deployment's
    # STAPEL_AGENT dict; they are read lazily, like everything here.
    base_url_setting = "OPENAI_COMPAT_BASE_URL"
    api_key_setting = "OPENAI_COMPAT_API_KEY"
    models_setting = "OPENAI_COMPAT_MODELS"
    proxy_setting = "OPENAI_COMPAT_PROXY"
    max_tokens_param_setting = "OPENAI_COMPAT_MAX_TOKENS_PARAM"

    @classmethod
    def _setting(cls, which: str, default=""):
        return getattr(agent_settings, getattr(cls, which), default)

    @classmethod
    def configuration_error(cls) -> str | None:
        # Only the base URL is mandatory: a self-hosted endpoint (vLLM,
        # Ollama, TEI) legitimately needs no key, so a missing API key is
        # not reported — the endpoint itself will 401 if it wanted one.
        if not (cls._setting("base_url_setting") or "").strip():
            return (
                f"{cls.base_url_setting} is empty — set "
                f"STAPEL_AGENT['{cls.base_url_setting}'] to a "
                "/chat/completions-compatible endpoint"
            )
        proxy = (cls._setting("proxy_setting") or "").strip()
        if proxy.startswith("socks"):
            # requests only learns SOCKS from PySocks; without it every call
            # dies with InvalidSchema at request time. Say so at boot instead.
            try:
                import socks  # noqa: F401  (PySocks)
            except ImportError:
                return (
                    f"{cls.proxy_setting} is a SOCKS URL but PySocks is not "
                    "installed — install stapel-agent[socks]"
                )
        param = cls._setting("max_tokens_param_setting")
        if param not in _MAX_TOKENS_PARAMS:
            return (
                f"{cls.max_tokens_param_setting}={param!r} is not one of "
                f"{sorted(_MAX_TOKENS_PARAMS)}"
            )
        return None

    @classmethod
    def _proxies(cls) -> dict | None:
        proxy = (cls._setting("proxy_setting") or "").strip()
        return {"http": proxy, "https": proxy} if proxy else None

    def resolve_model(self, model_size: str, default: str) -> str:
        models = type(self)._setting("models_setting") or {}
        return models.get(model_size) or default

    @classmethod
    def base_url(cls) -> str:
        return (cls._setting("base_url_setting") or "").rstrip("/")

    def complete(
        self,
        *,
        prompt: str,
        model: str,
        system_prompt: str | None = None,
        images: list | None = None,
        max_tokens: int | None = None,
        schema: dict | None = None,
        user_content_blocks: list | None = None,
    ) -> ProviderResult:
        if user_content_blocks:
            # supports_content_blocks is False, so the service never sends
            # them here; a direct caller is told plainly rather than having
            # its cache_control markers silently flattened away.
            raise ProviderError(
                "user_content_blocks is only supported by the anthropic provider",
                provider=self.name, reason="input",
            )
        cls = type(self)
        base_url = (cls._setting("base_url_setting") or "").rstrip("/")
        if not base_url:
            raise ProviderError(
                "OpenAI-compatible endpoint not configured — set "
                f"STAPEL_AGENT['{cls.base_url_setting}']",
                provider=self.name,
                reason="unavailable",
            )
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        if images:
            # Vision: multimodal content array — image parts (URL or
            # data URI) followed by the text part.
            parts = [_image_part(img) for img in images]
            parts.append({"type": "text", "text": prompt})
            messages.append({"role": "user", "content": parts})
        else:
            messages.append({"role": "user", "content": prompt})

        headers = {"Content-Type": "application/json"}
        api_key = cls._setting("api_key_setting")
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        payload = {
            "model": model,
            "messages": messages,
            cls._setting("max_tokens_param_setting"): int(
                max_tokens or agent_settings.MAX_TOKENS
            ),
        }
        if schema:
            # The OpenAI-flavoured spelling of constrained decoding.
            # `strict` is what makes it a decoder constraint rather than
            # a hint — without it the endpoint is free to return prose.
            #
            # And `strict` is exactly why the schema cannot go out as
            # pydantic emits it: the strict subset requires every property
            # to be listed in `required`, while pydantic omits anything
            # that has a default. One defaulted field and the endpoint
            # rejects the request before generating a token. The transform
            # lives here rather than at the caller because it is a demand
            # of this transport — the Anthropic path derives its own format
            # from the raw schema and must not see it.
            from stapel_core.schema_strict import to_strict_subset

            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": "result",
                    "schema": to_strict_subset(schema),
                    "strict": True,
                },
            }

        try:
            response = requests.post(
                f"{base_url}/chat/completions",
                json=payload,
                headers=headers,
                timeout=int(agent_settings.CLI_TIMEOUT),
                proxies=self._proxies(),
            )
        except requests.Timeout as exc:
            raise ProviderTimeout(
                "Execution timed out", provider=self.name
            ) from exc
        except requests.RequestException as exc:
            raise RetryableProviderError(
                f"OpenAI-compatible endpoint unreachable: {exc}",
                provider=self.name,
                reason="transport",
            ) from exc

        if response.status_code >= 400:
            # Classified, not flattened. This endpoint answers an
            # exhausted account with 403 and a sentence about credits;
            # as one undifferentiated ProviderError that ended every
            # summary of that day rather than moving to the next
            # provider (2026-09-20).
            raise status_error(
                response.status_code,
                response.text,
                provider=self.name,
                label="OpenAI-compatible endpoint",
            )
        try:
            data = response.json()
            text = data["choices"][0]["message"]["content"] or ""
        except (ValueError, LookupError, TypeError) as exc:
            raise RetryableProviderError(
                f"Unexpected response from OpenAI-compatible endpoint: {exc}",
                provider=self.name,
                reason="unavailable",
            ) from exc

        usage = data.get("usage") or {}
        details = usage.get("completion_tokens_details") or {}
        return ProviderResult(
            text=text,
            input_tokens=usage.get("prompt_tokens", 0) or 0,
            output_tokens=usage.get("completion_tokens", 0) or 0,
            thinking_tokens=details.get("reasoning_tokens", 0) or 0,
        )


def _image_part(img) -> dict:
    """Map an ``ImageRef`` to an OpenAI ``image_url`` content part
    (URL refs pass through; byte refs become data URIs)."""
    url = img.url or f"data:{img.mime};base64,{img.as_base64()}"
    return {"type": "image_url", "image_url": {"url": url}}


__all__ = ["OpenAICompatProvider"]
