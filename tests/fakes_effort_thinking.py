"""Test fakes for the 0.45.0 changes: a recording ``anthropic`` module (no
network, no API key) and a backend that declares ``supports_effort``.

Shared by the claude model, effort / thinking, streaming, refusal and
exact-id tests. Kept apart from ``fakes.py`` so the existing helpers stay
byte-for-byte what they were on 0.44.0.
"""
from __future__ import annotations

import sys
import types

from stapel_agent.tests.fakes import FakeProvider


def install_fake_anthropic(monkeypatch, *, message=None, create_error=None, stream_error=None):
    """Replace the ``anthropic`` module the provider imports.

    Returns the record the test reads: ``ctor`` (the client constructor
    kwargs, or None when the client was never built), ``create_calls`` and
    ``stream_calls`` (the kwargs of each call, in order). ``message`` is what
    both ``messages.create`` and the stream's ``get_final_message`` return.
    """
    record = {"ctor": None, "create_calls": [], "stream_calls": []}
    if message is None:
        usage = types.SimpleNamespace(
            input_tokens=9,
            output_tokens=4,
            cache_read_input_tokens=2,
            cache_creation_input_tokens=1,
        )
        block = types.SimpleNamespace(type="text", text='{"done": 1}')
        message = types.SimpleNamespace(
            content=[block], usage=usage, stop_reason="end_turn"
        )

    class _Stream:
        def __init__(self, final):
            self._final = final

        def __enter__(self):
            return self

        def __exit__(self, *exc_info):
            return False

        def get_final_message(self):
            return self._final

    class _Messages:
        def create(self, **kwargs):
            record["create_calls"].append(kwargs)
            if create_error is not None:
                raise create_error
            return message

        def stream(self, **kwargs):
            record["stream_calls"].append(kwargs)
            if stream_error is not None:
                raise stream_error
            return _Stream(message)

    class _Anthropic:
        def __init__(self, **kwargs):
            record["ctor"] = kwargs
            self.messages = _Messages()

    fake = types.ModuleType("anthropic")
    fake.Anthropic = _Anthropic
    monkeypatch.setitem(sys.modules, "anthropic", fake)
    return record


class EffortFakeProvider(FakeProvider):
    """A recording backend that declares ``supports_effort`` and keeps the
    effort it was handed in ``efforts`` (the list resets with ``reset``)."""

    name = "effort-fake"
    supports_effort = True
    efforts: list = []

    @classmethod
    def reset(cls):
        super().reset()
        cls.efforts = []

    def complete(self, *, prompt, model, system_prompt=None, images=None,
                 max_tokens=None, schema=None, thinking=None,
                 user_content_blocks=None, effort=None):
        type(self).efforts.append(effort)
        return super().complete(
            prompt=prompt,
            model=model,
            system_prompt=system_prompt,
            images=images,
            max_tokens=max_tokens,
            schema=schema,
            thinking=thinking,
            user_content_blocks=user_content_blocks,
        )
