"""Validation and inference tests for note-type configuration rules."""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

import pytest
import yaml

from ankiops.note_types import (
    ANKIOPS_KEY_FIELD,
    NoteField,
    NoteType,
)
from tests.support.deck_files import DeckFileHarness


def _write_basic_template_pair(note_type_dir: Path) -> None:
    (note_type_dir / "Front.template.anki").write_text("{{Term}}", encoding="utf-8")
    (note_type_dir / "Back.template.anki").write_text(
        "{{FrontSide}}<hr id=answer>{{Definition}}",
        encoding="utf-8",
    )


def test_loading_note_type_rejects_labels_with_spaces(tmp_path: Path) -> None:
    note_types = tmp_path / "note_types"
    note_type_dir = note_types / "Custom"
    note_type_dir.mkdir(parents=True)
    (note_type_dir / "note_type.yaml").write_text(
        yaml.safe_dump(
            {
                "fields": [
                    {"name": "Term", "label": "Term label:", "identifying": True}
                ],
                "styling": "style.css",
            }
        ),
        encoding="utf-8",
    )
    (note_type_dir / "style.css").write_text("", encoding="utf-8")
    _write_basic_template_pair(note_type_dir)

    with pytest.raises(ValueError, match="Field 'Term'.*must not contain spaces"):
        DeckFileHarness().load_note_types(note_types)


def test_label_reuse_same_field_and_identifying_is_allowed() -> None:
    """Label reuse is allowed globally when field and identifying are identical."""
    config_a = NoteType(
        name="TypeA",
        fields=[NoteField("Question", "Q:", identifying=True), ANKIOPS_KEY_FIELD],
    )
    config_b = NoteType(
        name="TypeB",
        fields=[
            NoteField("Question", "Q:", identifying=True),
            NoteField("Context", "CTX:", identifying=True),
        ],
    )
    NoteType.validate_configs([config_a, config_b])


def test_label_reuse_conflicting_identifying_fails() -> None:
    config_a = NoteType(
        name="TypeA",
        fields=[NoteField("Extra", "E:", identifying=True)],
    )
    config_b = NoteType(
        name="TypeB",
        fields=[NoteField("Extra", "E:", identifying=False)],
    )
    with pytest.raises(ValueError, match="conflicting identifying flag"):
        NoteType.validate_configs([config_a, config_b])


def test_register_conflict_with_reserved() -> None:
    """Ensure we can register a custom type with AnkiOps Key if it's identical."""
    config = NoteType(
        name="ConflictType",
        fields=[ANKIOPS_KEY_FIELD],  # Exact same field properties
    )
    # Should not raise
    NoteType.validate_configs([config])


def test_mandatory_set_collision() -> None:
    """Ensure two note types cannot have identical identifying fields."""
    config1 = NoteType(
        name="AnkiOpsType1",
        fields=[
            NoteField("Prop", "P:", identifying=True),
            NoteField("Val", "V:", identifying=True),
        ],
    )
    config2 = NoteType(
        name="AnkiOpsType2",
        fields=[
            NoteField("Prop", "P:", identifying=True),
            NoteField("Val", "V:", identifying=True),
        ],
    )

    with pytest.raises(ValueError, match="identical identifying fields"):
        NoteType.validate_configs([config1, config2])


def test_load_custom_from_dir() -> None:
    """Runtime loading uses local note_types only."""
    with tempfile.TemporaryDirectory() as tmpdir:
        note_types = Path(tmpdir)

        (note_types / "MyCustomType").mkdir(parents=True, exist_ok=True)
        yaml_path = note_types / "MyCustomType" / "note_type.yaml"

        data = {
            "fields": [
                {"name": "Term", "label": "TM:", "identifying": True},
                {"name": "Definition", "label": "D:", "identifying": True},
            ],
            "styling": "AnkiOpsStyling.css",
        }
        yaml_path.write_text(yaml.dump(data), encoding="utf-8")
        (note_types / "MyCustomType" / "AnkiOpsStyling.css").write_text(
            ".custom { color: red; }", encoding="utf-8"
        )
        _write_basic_template_pair(note_types / "MyCustomType")

        fs = DeckFileHarness()
        configs = fs.load_note_types(note_types)

        assert len(configs) == 1
        config = configs[0]

        assert sorted(
            [
                field_config.name
                for field_config in config.fields
                if field_config.identifying
            ]
        ) == [
            "Definition",
            "Term",
        ]
        assert config.source_files == frozenset(
            {
                Path("MyCustomType/note_type.yaml"),
                Path("MyCustomType/AnkiOpsStyling.css"),
                Path("MyCustomType/Front.template.anki"),
                Path("MyCustomType/Back.template.anki"),
            }
        )


def test_custom_note_type_templates_are_not_rewritten(tmp_path: Path) -> None:
    note_types = tmp_path / "note_types"
    note_type_dir = note_types / "Custom"
    note_type_dir.mkdir(parents=True)
    (note_type_dir / "note_type.yaml").write_text(
        yaml.safe_dump(
            {
                "fields": [{"name": "Term", "label": "TM:", "identifying": True}],
                "styling": "style.css",
            }
        ),
        encoding="utf-8",
    )
    (note_type_dir / "style.css").write_text("", encoding="utf-8")
    _write_basic_template_pair(note_type_dir)

    config = DeckFileHarness().load_note_types(note_types)[0]

    assert len(config.templates) == 1
    template = config.templates[0]
    assert template.front == "{{Term}}"
    assert template.back == "{{FrontSide}}<hr id=answer>{{Definition}}"


def test_default_note_type_templates_explicitly_load_mermaid_renderer(
    default_note_types_dir: Path,
) -> None:
    configs = DeckFileHarness().load_note_types(default_note_types_dir)

    assert configs
    assert all(
        '<script src="_ankiops_mermaid_renderer.js"' in template.front
        and '<script src="_ankiops_mermaid_renderer.js"' in template.back
        for config in configs
        for template in config.templates
    )


def test_ejected_default_note_types_omit_mermaid_runtime_assets(
    default_note_types_dir: Path,
) -> None:
    for asset_name in (
        "mermaid_cloze.js",
        "mermaid_renderer.js",
        "mermaid.min.js",
        "mermaid.LICENSE",
        "mermaid.THIRD_PARTY_NOTICES",
    ):
        assert not (default_note_types_dir / asset_name).exists()


def test_note_type_load_missing_dir_fails(tmp_path: Any) -> None:
    fs = DeckFileHarness()
    with pytest.raises(ValueError, match="directory not found"):
        fs.load_note_types(tmp_path / "missing_note_types")


def test_note_type_load_empty_dir_fails(tmp_path: Any) -> None:
    note_types = tmp_path / "note_types"
    note_types.mkdir(parents=True, exist_ok=True)

    fs = DeckFileHarness()
    with pytest.raises(ValueError, match="No note type definitions found"):
        fs.load_note_types(note_types)


def test_note_type_subdir_missing_note_type_yaml_fails(tmp_path: Any) -> None:
    note_types = tmp_path / "note_types"
    missing_config = note_types / "BadType"
    missing_config.mkdir(parents=True, exist_ok=True)

    fs = DeckFileHarness()
    with pytest.raises(ValueError, match="is missing note_type.yaml"):
        fs.load_note_types(note_types)


def test_require_styling_key() -> None:
    """Test that missing mandatory styling in per-folder YAML raises ValueError."""
    with tempfile.TemporaryDirectory() as tmpdir:
        note_types = Path(tmpdir)
        subdir = note_types / "BadType"
        subdir.mkdir()
        yaml_path = subdir / "note_type.yaml"
        # Missing 'styling' key
        data = {"fields": [{"name": "XField", "label": "XF:", "identifying": True}]}
        yaml_path.write_text(yaml.dump(data), encoding="utf-8")

        fs = DeckFileHarness()
        with pytest.raises(ValueError, match="missing mandatory 'styling' key"):
            fs.load_note_types(note_types)


def test_require_styling_key_for_ankiops_name_too() -> None:
    """No namespace-based exception: AnkiOps* names still require styling."""
    with tempfile.TemporaryDirectory() as tmpdir:
        note_types = Path(tmpdir)
        subdir = note_types / "AnkiOpsPretend"
        subdir.mkdir()
        yaml_path = subdir / "note_type.yaml"
        yaml_path.write_text(
            yaml.dump(
                {
                    "fields": [
                        {
                            "name": "Question",
                            "label": "QX:",
                            "identifying": True,
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )

        fs = DeckFileHarness()
        with pytest.raises(ValueError, match="missing mandatory 'styling' key"):
            fs.load_note_types(note_types)


def test_reject_name_key_in_note_type_yaml() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        note_types = Path(tmpdir)
        subdir = note_types / "BadType"
        subdir.mkdir()
        yaml_path = subdir / "note_type.yaml"
        yaml_path.write_text(
            yaml.dump(
                {
                    "name": "DifferentName",
                    "styling": "AnkiOpsStyling.css",
                    "fields": [{"name": "XField", "label": "XF:", "identifying": True}],
                }
            ),
            encoding="utf-8",
        )
        (subdir / "AnkiOpsStyling.css").write_text(".x{}", encoding="utf-8")

        fs = DeckFileHarness()
        with pytest.raises(ValueError, match="must not define 'name'"):
            fs.load_note_types(note_types)


def test_missing_styling_file_fails(tmp_path: Any) -> None:
    note_types = tmp_path / "note_types"
    subdir = note_types / "BrokenType"
    subdir.mkdir(parents=True, exist_ok=True)
    (subdir / "note_type.yaml").write_text(
        yaml.dump(
            {
                "fields": [{"name": "Term", "label": "TM:", "identifying": True}],
                "styling": "Missing.css",
            }
        ),
        encoding="utf-8",
    )
    _write_basic_template_pair(subdir)

    fs = DeckFileHarness()
    with pytest.raises(ValueError, match="references missing styling file"):
        fs.load_note_types(note_types)


def test_missing_template_file_fails(tmp_path: Any) -> None:
    note_types = tmp_path / "note_types"
    subdir = note_types / "BrokenType"
    subdir.mkdir(parents=True, exist_ok=True)
    (subdir / "note_type.yaml").write_text(
        yaml.dump(
            {
                "fields": [{"name": "Term", "label": "TM:", "identifying": True}],
                "styling": "Style.css",
                "templates": [
                    {
                        "name": "Card 1",
                        "front": "Front.template.anki",
                        "back": "Back.template.anki",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    (subdir / "Style.css").write_text(".card{}", encoding="utf-8")
    (subdir / "Front.template.anki").write_text("{{Term}}", encoding="utf-8")

    fs = DeckFileHarness()
    with pytest.raises(ValueError, match="references missing template file"):
        fs.load_note_types(note_types)


def test_template_requires_both_sides(tmp_path: Any) -> None:
    note_types = tmp_path / "note_types"
    subdir = note_types / "BrokenType"
    subdir.mkdir(parents=True)
    (subdir / "note_type.yaml").write_text(
        yaml.dump(
            {
                "fields": [{"name": "Term", "label": "TM:", "identifying": True}],
                "styling": "Style.css",
                "templates": [{"name": "Card 1", "front": "Front.template.anki"}],
            }
        ),
        encoding="utf-8",
    )
    (subdir / "Style.css").write_text(".card{}", encoding="utf-8")
    (subdir / "Front.template.anki").write_text("{{Term}}", encoding="utf-8")

    with pytest.raises(ValueError, match="template with invalid 'back'"):
        DeckFileHarness().load_note_types(note_types)


def test_label_collision_different_field() -> None:
    """A label cannot map to two different field names globally."""
    config1 = NoteType(
        name="Type1",
        fields=[NoteField("FieldA", "X:", identifying=True)],
    )
    config2 = NoteType(
        name="Type2",
        fields=[NoteField("FieldB", "X:", identifying=True)],
    )
    with pytest.raises(ValueError, match="maps to both"):
        NoteType.validate_configs([config1, config2])


def test_label_sharing_same_field_and_identifying_is_valid() -> None:
    """Sharing a label is valid when both field name and identifying match."""
    config1 = NoteType(
        name="Type1",
        fields=[NoteField("Description", "D:", identifying=True)],
    )
    config2 = NoteType(
        name="Type2",
        fields=[
            NoteField("Description", "D:", identifying=True),
            NoteField("Other", "O:", identifying=True),
        ],
    )
    NoteType.validate_configs([config1, config2])


def test_subset_inference() -> None:
    """Register a type that is a superset of another, verify inference."""
    base_domain = NoteType(
        name="BaseType",
        fields=[
            NoteField("BaseQ", "BQ:", identifying=True),
            NoteField("BaseA", "BA:", identifying=True),
        ],
    )
    super_domain = NoteType(
        name="SupersetType",
        fields=[
            NoteField("BaseQ", "SQ:", identifying=True),
            NoteField("BaseA", "SA:", identifying=True),
            NoteField("Context", "C:", identifying=True),
        ],
    )
    NoteType.validate_configs([base_domain, super_domain])

    fs = DeckFileHarness()
    fs.set_note_types([base_domain, super_domain])

    # Fields for Superset
    fields_super = {"BaseQ": "q", "BaseA": "c", "Context": "c"}
    assert fs._infer_note_type(fields_super) == "SupersetType"

    # Fields for Base (subset)
    fields_base = {"BaseQ": "q", "BaseA": "a"}
    assert fs._infer_note_type(fields_base) == "BaseType"


def test_reserved_ankiops_key() -> None:
    """Ensure reserved AnkiOps Key name cannot be used."""
    config = NoteType(
        name="BadName",
        fields=[NoteField(ANKIOPS_KEY_FIELD.name, "X:", identifying=False)],
    )
    with pytest.raises(ValueError, match="uses reserved field name"):
        NoteType.validate_configs([config])


def test_duplicate_field_names_within_note_type_fail() -> None:
    config = NoteType(
        name="DuplicateNames",
        fields=[
            NoteField("Question", "Q1:", identifying=True),
            NoteField("Question", "Q2:", identifying=False),
        ],
    )
    with pytest.raises(ValueError, match="duplicate field name"):
        NoteType.validate_configs([config])


def test_duplicate_field_labels_within_note_type_fail() -> None:
    config = NoteType(
        name="DuplicateLabels",
        fields=[
            NoteField("Question", "Q:", identifying=True),
            NoteField("Answer", "Q:", identifying=True),
        ],
    )
    with pytest.raises(ValueError, match="duplicate field label"):
        NoteType.validate_configs([config])


# --- Inference Tests ---


def test_inference_qa_vs_choice() -> None:
    """Verify {Q, A} matches QA (tighter) over Choice."""
    qa = NoteType(
        "QA",
        fields=[
            NoteField("Question", "Q:", identifying=True),
            NoteField("Answer", "A:", identifying=True),
        ],
    )
    choice = NoteType(
        "Choice",
        fields=[
            NoteField("Question", "QQ:", identifying=True),
            NoteField("Answer", "AA:", identifying=True),
            NoteField("Choice 1", "C1:", identifying=True),
        ],
        is_choice=True,
    )
    NoteType.validate_configs([qa, choice])
    fs = DeckFileHarness()
    fs.set_note_types([qa, choice])

    # {Q, A} -> QA (size 2) vs Choice (size > 2) -> QA wins
    qa_fields = {"Question": "val", "Answer": "val"}
    assert fs._infer_note_type(qa_fields) == "QA"

    # {Q, A, C1} -> Choice vs QA (rejection) -> Choice wins
    choice_fields = {"Question": "val", "Answer": "val", "Choice 1": "val"}
    assert fs._infer_note_type(choice_fields) == "Choice"


def test_inference_choice_resilience() -> None:
    """Verify Choice note is detected even if some choices are missing."""
    choice = NoteType(
        "Choice",
        fields=[
            NoteField("Question", "Q:", identifying=True),
            NoteField("Answer", "A:", identifying=True),
            NoteField("Choice 1", "C1:", identifying=True),
            NoteField("Choice 2", "C2:", identifying=True),
            NoteField("Choice 5", "C5:", identifying=True),
            NoteField("Choice 6", "C6:", identifying=True),
        ],
        is_choice=True,
    )
    NoteType.validate_configs([choice])
    fs = DeckFileHarness()
    fs.set_note_types([choice])

    # {Q, A, C5, C6} -> Choice
    note_fields = {"Question": "v", "Answer": "v", "Choice 5": "v", "Choice 6": "v"}
    assert fs._infer_note_type(note_fields) == "Choice"


def test_inference_with_non_identifying_fields() -> None:
    """Verify non-identifying fields don't interfere with inference."""
    qa = NoteType(
        "QA",
        fields=[
            NoteField("Question", "Q:", identifying=True),
            NoteField("Answer", "A:", identifying=True),
            NoteField("Extra", "E:", identifying=False),
        ],
    )
    NoteType.validate_configs([qa])
    fs = DeckFileHarness()
    fs.set_note_types([qa])

    # {Q, A, Extra} -> matches QA
    note_fields = {"Question": "v", "Answer": "v", "Extra": "ex"}
    assert fs._infer_note_type(note_fields) == "QA"


def test_inference_unknown_field_fails() -> None:
    """Verify that unknown fields cause inference failure."""
    qa = NoteType(
        "QA",
        fields=[
            NoteField("Question", "Q:", identifying=True),
            NoteField("Answer", "A:", identifying=True),
        ],
    )
    NoteType.validate_configs([qa])
    fs = DeckFileHarness()
    fs.set_note_types([qa])

    # {Q, A, Random} -> Fails
    note_fields = {"Question": "v", "Answer": "v", "Random": "r"}
    with pytest.raises(ValueError, match="Cannot determine note type"):
        fs._infer_note_type(note_fields)


def test_choice_validation_requires_choice_field_name() -> None:
    config = NoteType(
        name="BadChoice",
        is_choice=True,
        fields=[
            NoteField("MyQuestion", "XQ:", identifying=True),
            NoteField("MyAnswer", "XA:", identifying=True),
        ],
    )
    with pytest.raises(ValueError, match="containing the word 'choice' were found"):
        NoteType.validate_configs([config])


def test_choice_validation_requires_identifying_non_choice_field() -> None:
    config = NoteType(
        name="BadChoice",
        is_choice=True,
        fields=[
            NoteField("Question", "QX:", identifying=False),
            NoteField("Choice 1", "CX1:", identifying=True),
        ],
    )
    with pytest.raises(ValueError, match="no identifying non-choice field"):
        NoteType.validate_configs([config])


def test_choice_validation_requires_identifying_choice_field() -> None:
    config = NoteType(
        name="BadChoice",
        is_choice=True,
        fields=[
            NoteField("Question", "QX:", identifying=True),
            NoteField("Choice 1", "CX1:", identifying=False),
        ],
    )
    with pytest.raises(ValueError, match="no identifying choice field"):
        NoteType.validate_configs([config])


def test_choice_validation_passes_with_identifying_base_and_choice() -> None:
    config = NoteType(
        name="GoodChoice",
        is_choice=True,
        fields=[
            NoteField("Question", "XQ:", identifying=True),
            NoteField("Choice 1", "XC1:", identifying=True),
        ],
    )
    NoteType.validate_configs([config])
