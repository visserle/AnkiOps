"""Contracts for cloze-aware Mermaid rendering in the standard Cloze type."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).parents[3]
NOTE_TYPE_DIR = ROOT / "ankiops/default_note_types/AnkiOpsCloze"
CLOZE_HELPER = ROOT / "ankiops/default_note_types/mermaid_cloze.js"


def _run_renderer_helpers(payload: dict[str, Any]) -> Any:
    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js is needed to execute the Mermaid renderer helpers")

    runner = r"""
const input = JSON.parse(require('fs').readFileSync(0, 'utf8'));
const api = require(input.helper);
const result = input.cases.map(item => {
  const prepared = api.prepareClozeSource(
    item.source,
    item.active,
    item.hideInactive
  );
  return {
    source: prepared.source,
    clozes: prepared.clozes,
    front: api.replaceMarkedText(
      prepared.source,
      prepared.clozes,
      true,
      item.hideInactive
    ),
    back: api.replaceMarkedText(
      prepared.source,
      prepared.clozes,
      false,
      item.hideInactive
    ),
    parsedClozes: api.parseClozeSource(item.source).clozes.map(cloze => ({
      ordinals: cloze.ordinals,
      hint: cloze.hint
    }))
  };
});
console.log(JSON.stringify(result));
"""
    result = subprocess.run(
        [node, "-e", runner],
        input=json.dumps({"helper": str(CLOZE_HELPER), **payload}),
        text=True,
        capture_output=True,
        check=True,
    )
    return json.loads(result.stdout)


def test_cloze_templates_supply_raw_source_and_side_metadata() -> None:
    front = (NOTE_TYPE_DIR / "Front.template.anki").read_text(encoding="utf-8")
    back = (NOTE_TYPE_DIR / "Back.template.anki").read_text(encoding="utf-8")

    assert "{{cloze:Text}}" in front
    assert 'data-ankiops-cloze-side="front"' in front
    assert '<template id="ankiops-mermaid-cloze-source">{{Text}}</template>' in front
    assert '<script src="_ankiops_mermaid_cloze.js"></script>' in front
    assert front.index("_ankiops_mermaid_cloze.js") < front.index(
        "_ankiops_mermaid_renderer.js"
    )

    assert "{{edit:cloze:Text}}" in back
    assert 'data-ankiops-cloze-side="back"' in back
    assert '<template id="ankiops-mermaid-cloze-source">{{Text}}</template>' in back
    assert '<script src="_ankiops_mermaid_cloze.js"></script>' in back
    assert back.index("_ankiops_mermaid_cloze.js") < back.index(
        "_ankiops_mermaid_renderer.js"
    )


def test_active_cloze_is_rendered_with_full_answer_and_same_front_back_source() -> None:
    source = (
        'flowchart LR\nA --> C(Rounds {{c1::Rect::shape}})\nC --> D["{{c2::Rhombus}}"]'
    )
    front, back = _run_renderer_helpers(
        {
            "cases": [
                {"source": source, "active": ["1"]},
                {"source": source, "active": ["1"]},
            ]
        }
    )

    assert front["source"] == back["source"]
    assert front["clozes"] == [
        {"id": 1, "active": True, "answer": "Rect", "placeholder": "[shape]"}
    ]
    assert front["front"] == (
        'flowchart LR\nA --> C(Rounds [shape])\nC --> D["Rhombus"]'
    )
    assert front["back"] == ('flowchart LR\nA --> C(Rounds Rect)\nC --> D["Rhombus"]')


def test_partial_repeated_and_multi_ordinal_clozes_keep_their_answers() -> None:
    source = (
        "flowchart LR\n"
        'A["before {{c1::alpha}} and {{c2::beta}}"] --> '
        'B["{{c1,2::shared}}"]'
    )
    result = _run_renderer_helpers({"cases": [{"source": source, "active": ["2"]}]})[0]

    assert [cloze["answer"] for cloze in result["clozes"]] == ["beta", "shared"]
    assert result["front"] == (
        'flowchart LR\nA["before alpha and [...]"] --> B["[...]"]'
    )
    assert result["back"] == (
        'flowchart LR\nA["before alpha and beta"] --> B["shared"]'
    )


def test_nested_clozes_and_literal_mermaid_braces_are_distinguished() -> None:
    source = 'flowchart LR\nA{{Hexagon}} --> B["{{c1::outer {{c2::inner}}::hint}}"]'
    result = _run_renderer_helpers({"cases": [{"source": source, "active": ["1"]}]})[0]

    assert result["clozes"] == [
        {
            "id": 1,
            "active": True,
            "answer": "outer inner",
            "placeholder": "[hint]",
        }
    ]
    assert result["front"] == 'flowchart LR\nA{{Hexagon}} --> B["[hint]"]'
    assert result["back"] == 'flowchart LR\nA{{Hexagon}} --> B["outer inner"]'
    assert result["parsedClozes"] == [
        {"ordinals": ["1"], "hint": "hint"},
        {"ordinals": ["2"], "hint": None},
    ]


def test_hide_all_marks_inactive_clozes_for_toggle_reveal() -> None:
    source = 'flowchart LR\nA["{{c1::active}} / {{c2::hidden}}"]'
    result = _run_renderer_helpers(
        {"cases": [{"source": source, "active": ["1"], "hideInactive": True}]}
    )[0]

    assert [cloze["active"] for cloze in result["clozes"]] == [True, False]
    assert [cloze["answer"] for cloze in result["clozes"]] == ["active", "hidden"]
    assert result["front"] == 'flowchart LR\nA["[...] / [...]"]'
    assert result["back"] == 'flowchart LR\nA["active / [...]"]'
