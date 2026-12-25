from __future__ import annotations

from typing import Any

from tests.support.assertions import assert_summary


def _card_by_ordinal(world: Any, note_id: int, ordinal: int) -> dict[str, Any]:
    return next(
        world.mock_anki.cards[card_id]
        for card_id in world.mock_anki.notes[note_id]["cards"]
        if world.mock_anki.cards[card_id]["ord"] == ordinal
    )


def test_card_flags_only_import_update_clear_and_export_round_trip(world: Any) -> None:
    config = next(c for c in world.fs._note_types if c.name == "AnkiOpsQA")
    template_name = config.templates[0].name
    flags_key = f'"{template_name}": 3'
    path = world.write_raw_deck(
        "FlagOnly",
        "<!-- note_key: flag-only-key -->\n"
        f"<!-- flags: {{{flags_key}}} -->\n"
        "Q: A question\nA: An answer\n",
    )

    with world.db_session() as db:
        first = world.sync_import(db)
        assert_summary(first.summary, created=1, updated=0, errors=0)
        note_id = next(iter(world.mock_anki.notes))
        card = _card_by_ordinal(world, note_id, 0)
        assert card["flags"] == 3

        # A metadata-only edit must not be skipped by the import cache and must
        # not rewrite the note fields. Zero is an explicit clear.
        path.write_text(
            path.read_text(encoding="utf-8").replace(
                flags_key, f'"{template_name}": 0'
            ),
            encoding="utf-8",
        )
        world.mock_anki.calls.clear()
        clear_result = world.sync_import(db)
        assert_summary(clear_result.summary, created=0, updated=1, errors=0)
        assert card["flags"] == 0
        assert not any(
            action in {"updateNote", "updateNoteFields", "updateNoteTags"}
            for action, _params in world.mock_anki.calls
        )
        assert (
            sum(action == "setCardFlags" for action, _params in world.mock_anki.calls)
            == 1
        )

        world.mock_anki.calls.clear()
        no_op = world.sync_import(db)
        assert_summary(no_op.summary, created=0, updated=0, errors=0)
        assert not any(
            action == "setCardFlags" for action, _params in world.mock_anki.calls
        )

        # Anki->Markdown consumes the clear instruction once Anki confirms that
        # no cards are flagged. The missing comment then leaves flags unmanaged.
        exported_clear = world.sync_export(db)
        assert_summary(exported_clear.summary, created=0, updated=1, errors=0)
        assert "<!-- flags:" not in path.read_text(encoding="utf-8")

        reimport = world.sync_import(db)
        assert_summary(reimport.summary, created=0, updated=0, errors=0)
        assert card["flags"] == 0

        # A user-visible Anki edit is exported, including a flag-only change.
        card["flags"] = 6
        exported = world.sync_export(db)
        assert_summary(exported.summary, created=0, updated=1, errors=0)
        assert f'<!-- flags: {{"{template_name}": 6}} -->' in path.read_text(
            encoding="utf-8"
        )

        stable = world.sync_import(db)
        assert_summary(stable.summary, created=0, updated=0, errors=0)
        assert card["flags"] == 6


def test_missing_flags_metadata_leaves_anki_flags_unmanaged(world: Any) -> None:
    world.write_qa_deck("UnmanagedFlags", [("Question", "Answer", "unmanaged-key")])

    with world.db_session() as db:
        world.sync_import(db)
        note_id = next(iter(world.mock_anki.notes))
        card = _card_by_ordinal(world, note_id, 0)
        card["flags"] = 4
        world.mock_anki.calls.clear()

        result = world.sync_import(db)
        assert_summary(result.summary, created=0, updated=0, errors=0)
        assert card["flags"] == 4
        assert not any(
            action == "setCardFlags" for action, _params in world.mock_anki.calls
        )

        exported = world.sync_export(db)
        assert_summary(exported.summary, created=0, updated=1, errors=0)
        template_name = (
            next(c for c in world.fs._note_types if c.name == "AnkiOpsQA")
            .templates[0]
            .name
        )
        assert f'<!-- flags: {{"{template_name}": 4}} -->' in world.read_deck(
            "UnmanagedFlags"
        )


def test_empty_flags_comment_clears_existing_anki_flags_on_import(
    world: Any,
) -> None:
    world.write_raw_deck(
        "EmptyFlagsClear",
        "<!-- note_key: empty-clear-key -->\n"
        "<!-- flags: {} -->\n"
        "Q: Question\nA: Answer\n",
    )
    note_id = world.add_anki_note(
        deck_name="EmptyFlagsClear",
        fields={"Question": "Question", "Answer": "Answer"},
        note_key="empty-clear-key",
    )
    card = _card_by_ordinal(world, note_id, 0)
    card["flags"] = 4

    with world.db_session() as db:
        imported = world.sync_import(db)
        assert_summary(imported.summary, created=0, updated=1, errors=0)
        assert card["flags"] == 0


def test_keyless_empty_flags_comment_is_removed_on_export(world: Any) -> None:
    path = world.write_raw_deck(
        "KeylessFlags",
        "<!-- flags: {} -->\nQ: Question\nA: Answer\n",
    )
    world.add_anki_note(
        deck_name="KeylessFlags",
        fields={"Question": "Question", "Answer": "Answer"},
    )

    with world.db_session() as db:
        exported = world.sync_export(db)
        assert_summary(exported.summary, errors=0)
        rendered = path.read_text(encoding="utf-8")
        assert "<!-- flags:" not in rendered
        assert "<!-- note_key:" in rendered


def test_cloze_flags_follow_cloze_ordinals_when_cards_are_regenerated(
    world: Any,
) -> None:
    path = world.write_raw_deck(
        "ClozeFlags",
        "<!-- note_key: cloze-flags-key -->\n"
        '<!-- flags: {"Cloze::c1": 2, "Cloze::c3": 5} -->\n'
        "T: {{c1::first}} / {{c3::third}}\n",
    )

    with world.db_session() as db:
        first = world.sync_import(db)
        assert_summary(first.summary, created=1, updated=0, errors=0)
        note_id = next(iter(world.mock_anki.notes))
        assert {
            ordinal: _card_by_ordinal(world, note_id, ordinal)["flags"]
            for ordinal in [0, 2]
        } == {0: 2, 2: 5}

        # Replacing c3 with c2 removes Anki ordinal 2 and generates ordinal 1.
        # The c3 flag must not leak to the new c2 card.
        updated_content = (
            path.read_text(encoding="utf-8")
            .replace('"Cloze::c3": 5', '"Cloze::c2": 6')
            .replace("{{c3::third}}", "{{c2::second}}")
        )
        path.write_text(updated_content, encoding="utf-8")
        world.mock_anki.calls.clear()
        updated = world.sync_import(db)
        assert_summary(updated.summary, created=0, updated=1, errors=0)
        assert (
            sum(action == "setCardFlags" for action, _params in world.mock_anki.calls)
            == 1
        )
        assert (
            sum(action == "cardsInfo" for action, _params in world.mock_anki.calls) == 1
        )
        cards_by_ordinal = {
            world.mock_anki.cards[card_id]["ord"]: world.mock_anki.cards[card_id]
            for card_id in world.mock_anki.notes[note_id]["cards"]
        }
        assert set(cards_by_ordinal) == {0, 1}
        assert cards_by_ordinal[0]["flags"] == 2
        assert cards_by_ordinal[1]["flags"] == 6

        # Anki->Markdown uses the cloze suffix as part of the key and drops the
        # removed c3 entry instead of confusing it with the single template.
        cards_by_ordinal[1]["flags"] = 4
        exported = world.sync_export(db)
        assert_summary(exported.summary, created=0, updated=1, errors=0)
        rendered = path.read_text(encoding="utf-8")
        assert '"Cloze::c1": 2' in rendered
        assert '"Cloze::c2": 4' in rendered
        assert "Cloze::c3" not in rendered

        stable = world.sync_import(db)
        assert_summary(stable.summary, created=0, updated=0, errors=0)


def test_regular_multiple_templates_map_flags_by_ordinal(world: Any) -> None:
    path = world.write_raw_deck(
        "ReversedFlags",
        "<!-- note_key: reversed-flags-key -->\n"
        '<!-- flags: {"Card 1": 1, "Card 2": 7} -->\n'
        "F: Front\nB: Back\n",
    )

    with world.db_session() as db:
        imported = world.sync_import(db)
        assert_summary(imported.summary, created=1, updated=0, errors=0)
        note_id = next(iter(world.mock_anki.notes))
        assert _card_by_ordinal(world, note_id, 0)["flags"] == 1
        assert _card_by_ordinal(world, note_id, 1)["flags"] == 7

        path.write_text(
            path.read_text(encoding="utf-8").replace('"Card 2": 7', '"Card 2": 0'),
            encoding="utf-8",
        )
        updated = world.sync_import(db)
        assert_summary(updated.summary, created=0, updated=1, errors=0)
        assert _card_by_ordinal(world, note_id, 0)["flags"] == 1
        assert _card_by_ordinal(world, note_id, 1)["flags"] == 0

        exported = world.sync_export(db)
        assert_summary(exported.summary, created=0, updated=1, errors=0)
        rendered = path.read_text(encoding="utf-8")
        assert '<!-- flags: {"Card 1": 1} -->' in rendered
        assert '"Card 2": 0' not in rendered

        # Omitted card keys still mean flag 0 for a managed note.
        _card_by_ordinal(world, note_id, 1)["flags"] = 4
        reimported = world.sync_import(db)
        assert_summary(reimported.summary, created=0, updated=1, errors=0)
        assert _card_by_ordinal(world, note_id, 0)["flags"] == 1
        assert _card_by_ordinal(world, note_id, 1)["flags"] == 0
