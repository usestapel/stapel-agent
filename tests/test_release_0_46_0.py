"""0.46.0: the release facts. The version, the dated CHANGELOG entry and the
hand-written docs name ``STT_EXPLICIT_FALLBACKS`` (the generated contract files
are checked by ``make contract-check``, not here)."""
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_pyproject_version_is_0_46_0():
    data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert data["project"]["version"] == "0.46.0"


def test_changelog_has_a_0_46_0_entry_dated_2027_01_02():
    text = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    assert "## [0.46.0] — 2027-01-02" in text


def test_hand_written_docs_name_the_explicit_fallbacks():
    for name in ("MODULE.md", "CONFIG.MD"):
        text = (ROOT / name).read_text(encoding="utf-8")
        assert "STT_EXPLICIT_FALLBACKS" in text, name


def test_the_routing_keys_are_documented_as_settings_only():
    # All three are in conf.NO_ENV, so the table must not say "env".
    text = (ROOT / "CONFIG.MD").read_text(encoding="utf-8")
    for key in ("STT_FALLBACK_CHAIN", "STT_LANGUAGE_ROUTES", "STT_EXPLICIT_FALLBACKS"):
        assert f"| {key} | settings |" in text, key
