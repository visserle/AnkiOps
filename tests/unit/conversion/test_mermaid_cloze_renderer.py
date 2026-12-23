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
CLOZE_HELPER = ROOT / "ankiops/assets/mermaid/mermaid_cloze.js"


def _run_renderer_helpers(payload: dict[str, Any]) -> Any:
    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js is needed to execute the Mermaid renderer helpers")

    runner = r"""
const input = JSON.parse(require('fs').readFileSync(0, 'utf8'));
const api = require(input.helper);
const result = input.cases.map(item => {
  const prepare = (isFront, showAll) => api.prepareClozeSource(
    item.source,
    item.active,
    { isFront, hideInactive: item.hideInactive, showAll }
  );
  const front = prepare(true, false);
  const back = prepare(false, false);
  const backShown = prepare(false, true);
  return {
    frontSource: front.source,
    backSource: back.source,
    backShownSource: backShown.source,
    front: api.replaceMarkedText(front.source, front.clozes),
    back: api.replaceMarkedText(back.source, back.clozes),
    backShown: api.replaceMarkedText(backShown.source, backShown.clozes),
    frontClozes: front.clozes.map(cloze => ({
      display: cloze.display,
      placeholder: cloze.placeholder,
      className: cloze.className
    })),
    backClozes: back.clozes.map(cloze => ({
      display: cloze.display,
      placeholder: cloze.placeholder,
      className: cloze.className
    })),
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


def _run_active_ordinal_detection(cases: list[dict[str, Any]]) -> list[list[str]]:
    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js is needed to execute the Mermaid renderer helpers")

    runner = r"""
const input = JSON.parse(require('fs').readFileSync(0, 'utf8'));
const api = require(input.helper);
const result = input.cases.map(item => {
  const elements = item.marked.map(mark => ({
    classList: { contains: name => mark.classes.includes(name) },
    getAttribute: name => name === 'data-ordinal' ? mark.ordinal : null
  }));
  global.document = { querySelectorAll: () => elements };
  return api.activeOrdinals([], [], item.raw);
});
console.log(JSON.stringify(result));
"""
    result = subprocess.run(
        [node, "-e", runner],
        input=json.dumps({"helper": str(CLOZE_HELPER), "cases": cases}),
        text=True,
        capture_output=True,
        check=True,
    )
    return json.loads(result.stdout)


def test_active_ordinal_detection_disambiguates_shared_ordinals() -> None:
    detected = _run_active_ordinal_detection(
        [
            {
                "raw": "{{c1,2::shared}} {{c1::first}} {{c2::second}}",
                "marked": [
                    {"ordinal": "1,2", "classes": ["cloze"]},
                    {"ordinal": "2", "classes": ["cloze"]},
                ],
            },
            {
                "raw": "{{c1,2::shared}}",
                "marked": [{"ordinal": "1,2", "classes": ["cloze"]}],
            },
            {
                "raw": "{{c1,2::shared}} {{c2,3::shared too}}",
                "marked": [
                    {"ordinal": "1,2", "classes": ["cloze"]},
                    {"ordinal": "2,3", "classes": ["cloze"]},
                ],
            },
        ]
    )

    assert detected == [["2"], ["1"], ["2"]]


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


def test_svg_cloze_uses_anki_cloze_color() -> None:
    helper = CLOZE_HELPER.read_text(encoding="utf-8")

    assert 'element.setAttribute("fill", "currentColor");' in helper


def test_active_cloze_collapses_before_mermaid_layout() -> None:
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

    assert front["frontSource"] != back["backSource"]
    assert "Rect" not in front["frontSource"]
    assert "Rect" in back["backSource"]
    assert front["front"] == (
        'flowchart LR\nA --> C(Rounds [shape])\nC --> D["Rhombus"]'
    )
    assert front["back"] == ('flowchart LR\nA --> C(Rounds Rect)\nC --> D["Rhombus"]')


def test_hidden_answer_length_does_not_change_front_mermaid_source() -> None:
    short, long = _run_renderer_helpers(
        {
            "cases": [
                {"source": 'flowchart LR\nA["{{c1::ant}}"]', "active": ["1"]},
                {
                    "source": 'flowchart LR\nA["{{c1::extraordinarily long answer}}"]',
                    "active": ["1"],
                },
            ]
        }
    )

    assert short["frontSource"] == long["frontSource"]
    assert short["front"] == long["front"] == 'flowchart LR\nA["[...]"]'


def test_partial_repeated_and_multi_ordinal_clozes_keep_their_answers() -> None:
    source = (
        "flowchart LR\n"
        'A["before {{c1::alpha}} and {{c2::beta}}"] --> '
        'B["{{c1,2::shared}}"]'
    )
    result = _run_renderer_helpers({"cases": [{"source": source, "active": ["2"]}]})[0]

    assert result["front"] == (
        'flowchart LR\nA["before alpha and [...]"] --> B["[...]"]'
    )
    assert result["back"] == (
        'flowchart LR\nA["before alpha and beta"] --> B["shared"]'
    )


def test_nested_clozes_and_literal_mermaid_braces_are_distinguished() -> None:
    source = 'flowchart LR\nA{{Hexagon}} --> B["{{c1::outer {{c2::inner}}::hint}}"]'
    result = _run_renderer_helpers({"cases": [{"source": source, "active": ["1"]}]})[0]

    assert result["front"] == 'flowchart LR\nA{{Hexagon}} --> B["[hint]"]'
    assert result["back"] == 'flowchart LR\nA{{Hexagon}} --> B["outer inner"]'
    assert result["parsedClozes"] == [
        {"ordinals": ["1"], "hint": "hint"},
        {"ordinals": ["2"], "hint": None},
    ]


def test_hide_all_collapses_answers_until_show_all() -> None:
    source = (
        'flowchart LR\nA["{{c1::active::active hint}} / {{c2::hidden::hidden hint}}"]'
    )
    result = _run_renderer_helpers(
        {"cases": [{"source": source, "active": ["1"], "hideInactive": True}]}
    )[0]

    assert result["front"] == 'flowchart LR\nA["[active hint] / [...]"]'
    assert "active" not in result["frontSource"]
    assert "hidden" not in result["frontSource"]
    assert "hidden hint" not in result["front"]
    assert result["back"] == 'flowchart LR\nA["active / [...]"]'
    assert "active hint" not in result["back"]
    assert "hidden hint" not in result["back"]
    assert result["backShown"] == 'flowchart LR\nA["active / hidden"]'
    assert result["frontClozes"] == [
        {"display": "[active hint]", "placeholder": True, "className": "cloze"},
        {"display": "[...]", "placeholder": True, "className": "inactive-cloze"},
    ]
    assert result["backClozes"] == [
        {"display": "active", "placeholder": False, "className": "cloze"},
        {"display": "[...]", "placeholder": True, "className": "inactive-cloze"},
    ]
    assert "hidden" not in result["backSource"]
    assert "hidden" in result["backShownSource"]
