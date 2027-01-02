"""0.45.0 R8: the release facts. The version, the dated CHANGELOG entry and
the hand-written docs name the new fields (the generated contract files are
checked by ``make contract-check``, not here)."""
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_pyproject_version_is_0_45_0():
    data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert data["project"]["version"] == "0.45.0"


def test_changelog_has_a_0_45_0_entry_dated_2027_01_02():
    text = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    assert "## [0.45.0] — 2027-01-02" in text


def test_hand_written_docs_name_the_new_fields():
    for name in ("MODULE.md", "CONFIG.MD"):
        text = (ROOT / name).read_text(encoding="utf-8")
        assert "between_tools" in text, name
        assert "effort" in text, name
