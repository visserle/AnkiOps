from __future__ import annotations

from typing import Any

import pytest

from ankiops.card_flags import (
    anki_card_flags_by_ordinal,
    card_flag_key,
    card_ordinal_for_flag_key,
    card_ordinals_for_note,
    desired_flags_for_ordinals,
)
from ankiops.markdown import format_flags_comment, render_notes_to_markdown
from ankiops.notes import AnkiNote, Note


def test_flags_comment_round_trips_values_including_explicit_clear() -> None:
    raw = '<!-- flags: {"Card 1": 2, "Card 2": 0} -->'
    # The parser accepts comments on their own line and preserves zero so an
    # explicit clear remains representable in the canonical Markdown.
    from ankiops.markdown import parse_flags_comment

    flags = parse_flags_comment(raw)
    assert flags == {"Card 1": 2, "Card 2": 0}
    assert format_flags_comment(flags) == raw
    assert parse_flags_comment("Q: not metadata") is None
    assert format_flags_comment(None) is None
    assert format_flags_comment({}) == "<!-- flags: {} -->"


def test_flags_comment_rejects_invalid_json_duplicate_keys_and_values() -> None:
    from ankiops.markdown import parse_flags_comment

    with pytest.raises(ValueError, match="Invalid flags comment"):
        parse_flags_comment("<!-- flags: {not json} -->")
    with pytest.raises(ValueError, match="Duplicate flag key"):
        parse_flags_comment('<!-- flags: {"Card 1": 1, "Card 1": 2} -->')
    with pytest.raises(ValueError, match="integers from 0 to 7"):
        parse_flags_comment('<!-- flags: {"Card 1": true} -->')
    with pytest.raises(ValueError, match="integers from 0 to 7"):
        parse_flags_comment('<!-- flags: {"Card 1": 8} -->')


def test_flags_comment_in_fenced_markdown_is_field_content(
    fs: Any, tmp_path: Any
) -> None:
    path = tmp_path / "cloze.md"
    path.write_text(
        "T: before {{c1::real}}\n```markdown\n"
        '<!-- flags: {"Cloze::c1": 3} -->\n'
        "```\nafter"
    )

    note = fs.read_deck_file(path).notes[0]
    assert note.card_flags is None
    assert '<!-- flags: {"Cloze::c1": 3} -->' in note.fields["Text"]


def test_cloze_flags_reject_keys_without_a_cloze_number(fs: Any, tmp_path: Any) -> None:
    path = tmp_path / "cloze.md"
    path.write_text('<!-- flags: {"Cloze": 1} -->\nT: {{c1::text}}')

    with pytest.raises(ValueError, match="Unknown flag key 'Cloze'"):
        fs.read_deck_file(path)


def test_cloze_flags_use_cloze_number_not_the_single_template_name(
    fs: Any, tmp_path: Any
) -> None:
    path = tmp_path / "cloze.md"
    path.write_text(
        '<!-- flags: {"Cloze::c1": 3, "Cloze::c3": 0} -->\n'
        "T: {{c1::first}} / {{c3::third}}"
    )

    parsed = fs.read_deck_file(path).notes[0]
    config = next(c for c in fs._note_types if c.name == "AnkiOpsCloze")

    assert parsed.card_flags == {"Cloze::c1": 3, "Cloze::c3": 0}
    assert card_flag_key(config, 0) == "Cloze::c1"
    assert card_flag_key(config, 2) == "Cloze::c3"
    assert card_ordinal_for_flag_key(config, "Cloze::c1") == 0
    assert card_ordinal_for_flag_key(config, "Cloze::c3") == 2
    assert card_ordinals_for_note(parsed, config) == {0, 2}
    assert desired_flags_for_ordinals(parsed, config) == {0: 3, 2: 0}

    rendered = render_notes_to_markdown(
        [parsed], note_types_by_name={c.name: c for c in fs._note_types}
    )
    assert '<!-- flags: {"Cloze::c1": 3, "Cloze::c3": 0} -->' in rendered


def test_cloze_same_number_in_many_fields_maps_to_one_card(fs: Any) -> None:
    config = next(c for c in fs._note_types if c.name == "AnkiOpsCloze")
    note = Note(
        note_key=None,
        note_type=config.name,
        fields={
            "Text": "{{c2::one}}",
            "Extra": "{{c2::two}} {{c4::four}}",
        },
        card_flags={"Cloze::c2": 6},
    )
    assert card_ordinals_for_note(note, config) == {1, 3}
    assert desired_flags_for_ordinals(note, config) == {1: 6, 3: 0}


def test_regular_multi_template_flags_resolve_by_template_name(fs: Any) -> None:
    config = next(c for c in fs._note_types if c.name == "AnkiOpsReversed")
    first_name, second_name = (template.name for template in config.templates)
    note = Note(
        note_key=None,
        note_type=config.name,
        fields={},
        card_flags={first_name: 1, second_name: 7},
    )

    assert card_ordinal_for_flag_key(config, first_name) == 0
    assert card_ordinal_for_flag_key(config, second_name) == 1
    assert desired_flags_for_ordinals(note, config) == {0: 1, 1: 7}


def test_bulk_flags_include_zero_state_and_mask_non_color_bits(fs: Any) -> None:
    config = next(c for c in fs._note_types if c.name == "AnkiOpsCloze")
    note = AnkiNote(
        note_id=100,
        note_type=config.name,
        fields={"Text": "{{c1::first}} {{c2::second}}"},
        card_ids=[1001, 1002],
        tags=(),
    )
    cards = {
        1001: {"ord": 0, "flags": 0b1101},
        1002: {"ord": 1, "flags": 0},
    }

    flags_by_ordinal, flags_by_key = anki_card_flags_by_ordinal(note, config, cards)
    assert flags_by_ordinal == {0: 5, 1: 0}
    assert flags_by_key == {"Cloze::c1": 5, "Cloze::c2": 0}
