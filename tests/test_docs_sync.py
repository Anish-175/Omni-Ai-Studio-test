"""Tests that catch undocumented project files, stale ARCHITECTURE.md auto-sections, and malformed CHANGELOG.md."""

from __future__ import annotations

import unittest
from pathlib import Path

from docs.build_manual import (
    ARCHITECTURE_MD,
    CHANGELOG_MD,
    PROJECT_ROOT,
    build_architecture_auto_blocks,
    discover_project_files,
    parse_changelog_entries,
    render_synced_architecture_text,
)


class TestDocsSync(unittest.TestCase):
    def test_every_tracked_file_is_documented_in_architecture_md(self) -> None:
        self.assertTrue(ARCHITECTURE_MD.exists(), "docs/ARCHITECTURE.md is missing.")
        arch_text = ARCHITECTURE_MD.read_text(encoding="utf-8")
        missing = [
            rel
            for rel in discover_project_files(PROJECT_ROOT)
            if f"`{rel}`" not in arch_text
        ]
        self.assertEqual(
            missing,
            [],
            f"Undocumented file(s) missing from docs/ARCHITECTURE.md — run `python docs/build_manual.py`: {missing}",
        )

    def test_architecture_auto_generated_sections_are_not_stale(self) -> None:
        current = ARCHITECTURE_MD.read_text(encoding="utf-8")
        live_blocks = build_architecture_auto_blocks(PROJECT_ROOT)
        expected = render_synced_architecture_text(current, live_blocks)
        self.assertEqual(
            current,
            expected,
            "docs/ARCHITECTURE.md auto-generated sections are stale! Run `python docs/build_manual.py`.",
        )

    def test_changelog_has_structured_decision_entries(self) -> None:
        self.assertTrue(CHANGELOG_MD.exists(), "docs/CHANGELOG.md is missing.")
        entries = parse_changelog_entries(CHANGELOG_MD, limit=10)
        self.assertGreaterEqual(len(entries), 3, "Expected at least 3 changelog entries.")
        for entry in entries:
            body = entry["body"]
            self.assertIn("**What changed:**", body, f"Missing 'What changed' in {entry['title']}")
            self.assertIn("**Why it was implemented:**", body, f"Missing 'Why it was implemented' in {entry['title']}")
            self.assertIn("**Affected files:**", body, f"Missing 'Affected files' in {entry['title']}")


if __name__ == "__main__":
    unittest.main()
