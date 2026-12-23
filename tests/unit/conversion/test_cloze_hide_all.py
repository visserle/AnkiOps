"""Static contracts for the ClozeHideAll Anki templates."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest


@pytest.fixture(scope="module")
def template_dir() -> Path:
    return Path(__file__).parents[3] / "ankiops/default_note_types/AnkiOpsClozeHideAll"


@pytest.mark.parametrize(
    ("filename", "raw_field_tag"),
    [
        ("Front.template.anki", "{{Text}}"),
        ("Back.template.anki", "{{edit:Text}}"),
    ],
)
def test_templates_keep_one_rendered_cloze_probe_and_one_raw_source(
    template_dir: Any, filename: Any, raw_field_tag: Any
) -> None:
    template = (template_dir / filename).read_text(encoding="utf-8")

    assert template.count("{{cloze:Text}}") == 1
    assert template.count(raw_field_tag) == 1
    assert 'id="cloze_rendered"' in template
    assert 'id="hidden_raw"' in template
    assert 'id="content_display"' in template


def _render_inline_template(
    template_dir: Path,
    filename: str,
    raw: str,
    rendered_ordinals: list[str],
) -> str:
    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js is needed to execute the inline template renderer")

    template = (template_dir / filename).read_text(encoding="utf-8")
    script = re.search(r"<script>\s*(.*?)\s*</script>", template, re.DOTALL)
    assert script is not None
    runner = r"""
const input = JSON.parse(require('fs').readFileSync(0, 'utf8'));
const activeElements = input.ordinals.map(ordinal => ({
  classList: { contains: () => false },
  getAttribute: name => name === 'data-ordinal' ? ordinal : null
}));
const fields = {
  hidden_raw: { innerHTML: input.raw },
  cloze_rendered: { innerHTML: '' },
  content_display: {},
  cloze_toggle: { addEventListener: function () {} }
};
global.document = {
  body: { className: '' },
  getElementById: id => fields[id] || null,
  createElement: () => ({
    set innerHTML(value) {},
    querySelectorAll: selector => activeElements
  })
};
global.window = global;
new Function(input.script)();
console.log(JSON.stringify(fields.content_display.innerHTML));
"""
    result = subprocess.run(
        [node, "-e", runner],
        input=json.dumps(
            {
                "script": script.group(1),
                "raw": raw,
                "ordinals": rendered_ordinals,
            }
        ),
        text=True,
        capture_output=True,
        check=True,
    )
    return json.loads(result.stdout)


def test_templates_render_shared_ordinal_clozes_on_each_matching_card(
    template_dir: Any,
) -> None:
    raw = "{{c1,2::shared::common}} / {{c1::first}} / {{c2::second}}"
    rendered_ordinals = ["1,2", "2"]

    front = _render_inline_template(
        template_dir, "Front.template.anki", raw, rendered_ordinals
    )
    back = _render_inline_template(
        template_dir, "Back.template.anki", raw, rendered_ordinals
    )

    assert front == (
        "<span class='cloze' data-ordinal='1,2'>[common]</span> / "
        "<span class='inactive-cloze' aria-label='hidden cloze'>[...]</span> / "
        "<span class='cloze' data-ordinal='2'>[...]</span>"
    )
    assert back == (
        "<span class='cloze' data-ordinal='1,2'>shared</span> / "
        "<span class='inactive-cloze' data-cloze-id='inactive-1'>[...]</span> / "
        "<span class='cloze' data-ordinal='2'>second</span>"
    )


def test_back_template_keeps_show_all_toggle(template_dir: Any) -> None:
    template = (template_dir / "Back.template.anki").read_text(encoding="utf-8")

    assert '<button id="cloze_toggle"' in template
    assert 'type="button"' in template
    assert 'onclick="window.ankiOpsToggleHideAllV13(this)"' in template
    assert "window.ankiOpsToggleHideAllV13 = function (toggle)" in template
    assert "Show All" in template
    assert "Hide All" in template
    assert "ankiOpsMermaidToggleHideAllV13(show)" in template


def test_hidden_clozes_use_italic_placeholders(template_dir: Any) -> None:
    front = (template_dir / "Front.template.anki").read_text(encoding="utf-8")
    back = (template_dir / "Back.template.anki").read_text(encoding="utf-8")
    styling = (template_dir / "ClozeHideAllStyling.css").read_text(encoding="utf-8")

    assert "class='cloze' data-ordinal='" in front
    assert 'var display = parsed.hint ? "[" + parsed.hint + "]" : "[...]";' in front
    assert 'data-ordinal=\'" + idx + "\'>" + display + "</span>";' in front
    assert "class='inactive-cloze' aria-label='hidden cloze'>[...]</span>" in front
    assert "class='inactive-cloze' data-cloze-id='" in back
    assert ">[...]</span>" in back
    assert 'el.innerHTML = "[...]";' in back
    assert "color: inherit;" in styling
    assert "font-weight: normal;" in styling
    assert "font-style: italic;" in styling
    assert ".inactive-cloze.revealed" in styling
    assert "font-style: normal;" in styling
    assert ".cloze-toggle-container" in styling
    assert "text-align: center;" in styling
    assert "position: fixed" not in styling
    assert "min-height: 44px;" in styling
    assert "touch-action: manipulation;" in styling


@pytest.mark.parametrize(
    ("filename", "side"),
    [("Front.template.anki", "front"), ("Back.template.anki", "back")],
)
def test_templates_enable_mermaid_cloze_hide_all(
    template_dir: Any, filename: Any, side: Any
) -> None:
    template = (template_dir / filename).read_text(encoding="utf-8")

    helper_pos = template.index("_ankiops_mermaid_cloze.js")
    renderer_pos = template.index("_ankiops_mermaid_renderer.js")
    assert helper_pos < renderer_pos
    assert f'data-ankiops-cloze-side="{side}"' in template
    assert 'data-ankiops-cloze-mode="hide-all"' in template
    assert "data-ordinal='\" + idx + \"'" in template


@pytest.mark.parametrize("filename", ["Front.template.anki", "Back.template.anki"])
def test_templates_prefer_anki_cloze_ordinal_before_body_class_fallback(
    template_dir: Any, filename: Any
) -> None:
    template = (template_dir / filename).read_text(encoding="utf-8")

    ordinal_pos = template.index("activeOrdinalFromRendered")
    signature_pos = template.index("var renderedSig = normalizeSignature(rendered)")
    body_class_pos = template.index("document.body.className")

    assert ordinal_pos < signature_pos
    assert ordinal_pos < body_class_pos


@pytest.mark.parametrize("filename", ["Front.template.anki", "Back.template.anki"])
def test_templates_use_anki_ordinal_only_for_active_known_clozes(
    template_dir: Any, filename: Any
) -> None:
    template = (template_dir / filename).read_text(encoding="utf-8")

    assert 'querySelectorAll(".cloze[data-ordinal]")' in template
    assert '!hasClass(el, "cloze-inactive")' in template
    assert "indices.indexOf(ordinal) !== -1" in template
    assert "matching.length === 1" in template
    assert 'idx.split(",").indexOf(activeIdx) !== -1' in template


@pytest.mark.parametrize(
    ("filename", "simulation"),
    [
        ("Front.template.anki", "simulateFront"),
        ("Back.template.anki", "simulateBack"),
    ],
)
def test_templates_preserve_active_cloze_boundaries_for_duplicate_content_detection(
    template_dir: Any, filename: Any, simulation: Any
) -> None:
    template = (template_dir / filename).read_text(encoding="utf-8")

    rendered_signature = "var renderedSig = normalizeSignature(rendered)"
    simulated_signature = f"normalizeSignature({simulation}(raw, idx))"

    assert 'hasClass(node, "cloze") && !hasClass(node, "cloze-inactive")' in template
    assert 'return "[[CLOZE]]" + out + "[[/CLOZE]]";' in template
    assert template.index(rendered_signature) < template.index(simulated_signature)
