"""0.44.0 payloads keep their exact wire body (backward compatibility). The
golden file was written by the 0.44.0 code before any 0.45.0 change; every
later version must reproduce it byte for byte.

The guard drives ``services.complete`` with the recording ``anthropic`` fake
and compares the JSON of each ``messages.create`` call with the golden text.
"""
import json
from pathlib import Path

import pytest

from stapel_agent import services
from stapel_agent.images.base import ImageRef
from stapel_agent.models import PromptSource
from stapel_agent.tests.fakes_effort_thinking import install_fake_anthropic

GOLDEN = Path(__file__).resolve().parent / "fixtures" / "wire_0_44_0.json"

SCHEMA = {
    "type": "object",
    "properties": {"answer": {"type": "string"}},
    "required": ["answer"],
}

#: name -> keyword arguments of services.complete (prompt and model_size
#: are positional there). Every entry is a payload 0.44.0 accepted.
PAYLOADS = (
    ("small_plain", {"prompt": "hello", "model_size": "small"}),
    ("medium_system_and_cap", {
        "prompt": "hello", "model_size": "medium",
        "system_prompt": "be brief", "max_tokens": 6000,
    }),
    ("large_schema_thinking_disabled", {
        "prompt": "json please", "model_size": "large",
        "schema": SCHEMA, "thinking": "disabled", "max_tokens": 6000,
    }),
    ("xlarge_thinking_adaptive", {
        "prompt": "think", "model_size": "xlarge",
        "thinking": "adaptive", "max_tokens": 16000,
    }),
    ("medium_content_blocks", {
        "prompt": "", "model_size": "medium",
        "user_content_blocks": [
            {"type": "text", "text": "shared transcript",
             "cache_control": {"type": "ephemeral", "ttl": "1h"}},
            {"type": "text", "text": "question?"},
        ],
    }),
    ("medium_image_url", {
        "prompt": "what is this", "model_size": "medium",
        "images": [ImageRef.from_payload({"url": "https://example.test/cat.png"})],
    }),
)


def _capture(settings, monkeypatch) -> dict:
    """The JSON body of the ``messages.create`` call for every payload."""
    settings.STAPEL_AGENT = {"ANTHROPIC_API_KEY": "test-key"}
    out = {}
    for name, kwargs in PAYLOADS:
        args = dict(kwargs)
        prompt = args.pop("prompt")
        model_size = args.pop("model_size")
        record = install_fake_anthropic(monkeypatch)
        result = services.complete(
            prompt,
            model_size,
            source=PromptSource.OTHER,
            skip_cache=True,
            **args,
        )
        assert result["status"] == "ok", (name, result)
        assert len(record["create_calls"]) == 1, name
        out[name] = json.dumps(record["create_calls"][0], ensure_ascii=False)
    return out


@pytest.mark.django_db
def test_wire_body_of_every_0_44_0_payload_is_unchanged(settings, monkeypatch):
    got = _capture(settings, monkeypatch)
    expected = json.loads(GOLDEN.read_text(encoding="utf-8"))
    assert sorted(got) == sorted(expected)
    for name in expected:
        assert got[name] == expected[name], name
