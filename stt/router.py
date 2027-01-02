"""Language-aware STT provider routing (the hardcoded language matrix is
replaced by the ``STT_LANGUAGE_ROUTES`` setting).

``select_chain`` returns provider *names* in try-order. The service walks
the chain on failure — fallback kicks in only on
``RetryableTranscriptionError``, never on fatal ``TranscriptionError``.

Precedence:

1. explicit ``provider`` in the request → single-name chain, NO fallback
   (when QA pins a provider, masking its failures via fallback would
   defeat the purpose — ported intent) — UNLESS the host lists fallbacks
   for that provider in ``STT_EXPLICIT_FALLBACKS`` (0.46.0): then
   ``[provider] + those fallbacks``, and nothing else about the walk
   changes;
2. ``STT_LANGUAGE_ROUTES[lang]`` (language matrix, e.g.
   ``{"ru": ["gigaam", "whisper-http"]}``);
3. ``[DEFAULT_STT_PROVIDER] + STT_FALLBACK_CHAIN``.
"""
from __future__ import annotations

from typing import Optional

from ..conf import agent_settings
from .languages import canonical_language, route_keys


def select_chain(
    language: Optional[str], *, provider: Optional[str] = None
) -> list[str]:
    """Ordered, de-duplicated provider names to try.

    The route lookup is done on the CANONICAL language (see
    :mod:`stapel_agent.stt.languages`): a route stated as ``{"ru": [...]}``
    fires for ``ru``, ``rus`` and ``RUS`` alike, which it did not before
    0.25.0 — the three-letter spelling missed the matrix and was quietly
    transcribed by the default chain. Keys are tried most-specific first,
    so ``{"pt-BR": [...], "pt": [...]}`` is now expressible; the routes
    dict itself is canonicalised too, so a host that wrote ``{"eng": ...}``
    is matched by ``en``.
    """
    if provider:
        # 0.46.0: a host may list fallbacks for one explicit provider. A name
        # it does not list gets [provider] alone, as in every earlier release.
        fallbacks = explicit_fallbacks().get(provider, [])
        return _dedupe([provider, *fallbacks])

    try:
        lang = canonical_language(language)
    except Exception:
        # An unresolvable code is refused at the boundary; here — where a
        # raise would turn a routing question into a crash — it simply
        # selects no route and falls through to the default chain.
        lang = None
    routes = _canonical_routes(agent_settings.STT_LANGUAGE_ROUTES or {})
    chain: list[str] = []
    for key in route_keys(lang):
        if key in routes:
            chain = list(routes[key] or [])
            break
    if not chain:
        chain = [agent_settings.DEFAULT_STT_PROVIDER] + list(
            agent_settings.STT_FALLBACK_CHAIN or []
        )

    return _dedupe(chain)


def _dedupe(names) -> list[str]:
    """Drop falsy names and repeats, keeping the first occurrence in order."""
    seen: set[str] = set()
    ordered: list[str] = []
    for name in names:
        if name and name not in seen:
            seen.add(name)
            ordered.append(name)
    return ordered


def explicit_fallbacks() -> dict[str, list[str]]:
    """The usable part of ``STT_EXPLICIT_FALLBACKS``, read the way the router reads it.

    One read for the router and for ``services.stt_catalog``, so the catalogue
    shows what a pinned call walks. A misconfigured setting degrades instead of
    raising on every call: ``checks.py`` names the problem at startup (W004),
    and here the bad part contributes nothing. A setting that is not a dict is
    read as empty. A key that is not a non-empty string and a value that is not
    a list or tuple are dropped; so are entries that are not non-empty strings,
    and a key left with no names. Every name returned is text.
    """
    raw = agent_settings.STT_EXPLICIT_FALLBACKS or {}
    if not isinstance(raw, dict):
        return {}
    usable: dict[str, list[str]] = {}
    for pinned, chain in raw.items():
        if not isinstance(pinned, str) or not pinned:
            continue
        if not isinstance(chain, (list, tuple)):
            continue
        names = [name for name in chain if isinstance(name, str) and name]
        if names:
            usable[pinned] = names
    return usable


def _canonical_routes(routes: dict) -> dict:
    """``STT_LANGUAGE_ROUTES`` re-keyed to canonical codes.

    A host's spelling is a host's business: ``{"eng": [...]}`` and
    ``{"pt_BR": [...]}`` are the same routes as ``{"en": ...}`` and
    ``{"pt-BR": ...}``, and a matrix that only fires when the caller and
    the settings file happen to agree on a spelling is the defect this
    release closes, not half of it. A key that cannot be canonicalised is
    kept verbatim — a refusal here would take a deployment's whole STT
    surface down over one unused row.
    """
    out: dict = {}
    for key, value in routes.items():
        try:
            canonical = canonical_language(key)
        except Exception:
            canonical = None
        out.setdefault(canonical or str(key), value)
    return out


__all__ = ["select_chain"]
