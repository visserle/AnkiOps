"""Import matrix scenarios (Markdown -> Anki) for full-sync behavior."""

from __future__ import annotations

import logging
import shutil
from typing import Any

import pytest

from tests.support.assertions import assert_summary


def _copy_qa_note_type(world: Any, new_name: str) -> None:
    shutil.copytree(
        world.note_types_dir / "AnkiOpsQA",
        world.note_types_dir / new_name,
    )


def _write_explicit_qa_deck(
    world: Any, deck_name: str, note_type: str, note_key: str
) -> Any:
    world.deck_path(deck_name).write_text(
        "\n".join(
            [
                f"<!-- note_key: {note_key} -->",
                f"<!-- note_type: {note_type} -->",
                "Q: Path changed Q",
                "A: Path changed A",
            ]
        )
        + "\n",
        encoding="utf-8",
    )


def _ankiops_key_find_note_queries(world: Any) -> list[str]:
    return [
        params.get("query", "")
        for action, params in world.mock_anki.calls
        if action == "findNotes" and "AnkiOps Key:" in params.get("query", "")
    ]


def test_imp_fresh_create_001_creates_note_and_writes_key(world: Any) -> None:
    """IMP-FRESH-CREATE-001."""
    world.write_qa_deck("FreshDeck", [("Fresh Q", "Fresh A", None)])

    with world.db_session() as db:
        result = world.sync_import(db)

        assert_summary(
            result.summary, created=1, updated=0, moved=0, deleted=0, errors=0
        )
        assert len(world.mock_anki.notes) == 1

        note_keys = world.extract_note_keys("FreshDeck")
        assert len(note_keys) == 1
        assert "<!-- note_type: AnkiOpsQA -->" in world.read_deck("FreshDeck")

        note_id = next(iter(world.mock_anki.notes.keys()))
        assert (
            world.mock_anki.notes[note_id]["fields"]["AnkiOps Key"]["value"]
            == note_keys[0]
        )
        assert db.resolve_note_ids([note_keys[0]]).get(note_keys[0]) == note_id


def test_imp_fresh_create_accepts_whitespace_around_note_separator(
    world: Any,
) -> None:
    world.write_deck(
        "WhitespaceSeparator",
        "Q: First question\nA: First answer\n\n"
        "     \n---  \n            \n\n"
        "Q: Second question\nA: Second answer",
    )

    with world.db_session() as db:
        result = world.sync_import(db)

        assert_summary(
            result.summary, created=2, updated=0, moved=0, deleted=0, errors=0
        )
        questions = {
            note["fields"]["Question"]["value"]
            for note in world.mock_anki.notes.values()
        }
        assert questions == {"First question", "Second question"}


def test_imp_fresh_create_002_creates_note_with_tags(world: Any) -> None:
    """Import should create Anki notes with Markdown tags."""
    world.write_qa_deck(
        "TaggedFreshDeck",
        [("Tagged Q", "Tagged A", None, ("z", "high-yield", "z"))],
    )

    with world.db_session() as db:
        result = world.sync_import(db)

        assert_summary(
            result.summary, created=1, updated=0, moved=0, deleted=0, errors=0
        )
        note_id = next(iter(world.mock_anki.notes.keys()))
        assert world.mock_anki.notes[note_id]["tags"] == ["high-yield", "z"]
        content = world.read_deck("TaggedFreshDeck")
        assert content.index("<!-- note_key:") < content.index("<!-- note_type:")
        assert content.index("<!-- note_type:") < content.index("<!-- tags:")


def test_imp_fresh_create_003_ignores_readme_docs(world: Any) -> None:
    """Import should not treat README docs as decks."""
    world.write_qa_deck("FreshDeck", [("Fresh Q", "Fresh A", None)])
    (world.root / "README.md").write_text(
        "Q: Docs Q\nA: Docs A",
        encoding="utf-8",
    )

    with world.db_session() as db:
        result = world.sync_import(db)

        assert_summary(
            result.summary, created=1, updated=0, moved=0, deleted=0, errors=0
        )
        deck_names = {
            world.mock_anki.cards[card_id]["deckName"]
            for note in world.mock_anki.notes.values()
            for card_id in note["cards"]
        }
        assert deck_names == {"FreshDeck"}


def test_imp_fresh_create_004_assigns_keys_to_duplicate_first_line_notes(
    world: Any,
) -> None:
    """Import should key repeated prompts without merging their note blocks."""
    world.write_qa_deck(
        "DuplicateFirstLineDeck",
        [
            ("Same prompt", "First answer", None),
            ("Same prompt", "Second answer", None),
        ],
    )

    with world.db_session() as db:
        result = world.sync_import(db)

    assert_summary(result.summary, created=2, updated=0, moved=0, deleted=0, errors=0)
    content = world.read_deck("DuplicateFirstLineDeck")
    assert content.count("<!-- note_key:") == 2
    assert content.count("<!-- note_type: AnkiOpsQA -->") == 2
    assert "A: First answer" in content
    assert "A: Second answer" in content
    assert len(world.mock_anki.notes) == 2


def test_imp_run_update_001_updates_existing_note(world: Any) -> None:
    """IMP-RUN-UPDATE-001."""
    note_key = "imp-run-update-001"
    note_id = world.add_qa_note(
        deck_name="RunDeck",
        question="Original Q",
        answer="Original A",
        note_key=note_key,
    )

    world.write_qa_deck("RunDeck", [("Original Q", "Updated A", note_key)])

    with world.db_session() as db:
        db.upsert_note_links([(note_key, note_id)])

        result = world.sync_import(db)

        assert_summary(
            result.summary, created=0, updated=1, moved=0, deleted=0, errors=0
        )
        assert (
            world.mock_anki.notes[note_id]["fields"]["Answer"]["value"] == "Updated A"
        )
        assert _ankiops_key_find_note_queries(world) == []


def test_imp_run_update_003_tag_only_edit_updates_existing_note(world: Any) -> None:
    """Markdown tag changes should update Anki even when fields match."""
    note_key = "imp-run-update-tags-001"
    note_id = world.add_qa_note(
        deck_name="TagUpdateDeck",
        question="Original Q",
        answer="Original A",
        note_key=note_key,
        tags=("old",),
    )

    world.write_qa_deck(
        "TagUpdateDeck",
        [("Original Q", "Original A", note_key, ("new", "z"))],
    )

    with world.db_session() as db:
        db.upsert_note_links([(note_key, note_id)])
        result = world.sync_import(db)

        assert_summary(
            result.summary, created=0, updated=1, moved=0, deleted=0, errors=0
        )
        assert world.mock_anki.notes[note_id]["tags"] == ["new", "z"]


def test_imp_run_update_004_missing_tags_comment_clears_anki_tags(world: Any) -> None:
    """Markdown without tags should make Anki tags empty."""
    note_key = "imp-run-update-tags-002"
    note_id = world.add_qa_note(
        deck_name="TagClearDeck",
        question="Original Q",
        answer="Original A",
        note_key=note_key,
        tags=("old",),
    )

    world.write_qa_deck("TagClearDeck", [("Original Q", "Original A", note_key)])

    with world.db_session() as db:
        db.upsert_note_links([(note_key, note_id)])
        result = world.sync_import(db)

        assert_summary(
            result.summary, created=0, updated=1, moved=0, deleted=0, errors=0
        )
        assert world.mock_anki.notes[note_id]["tags"] == []


def test_imp_run_move_001_moves_note_between_decks(world: Any) -> None:
    """IMP-RUN-MOVE-001."""
    note_key = "imp-run-move-001"
    note_id = world.add_qa_note(
        deck_name="SourceDeck",
        question="Move Q",
        answer="Move A",
        note_key=note_key,
    )

    world.write_qa_deck("SourceDeck", [])
    world.write_qa_deck("TargetDeck", [("Move Q", "Move A", note_key)])

    with world.db_session() as db:
        db.upsert_note_links([(note_key, note_id)])

        result = world.sync_import(db)

        assert_summary(
            result.summary, created=0, updated=0, moved=1, deleted=0, errors=0
        )
        card_id = world.mock_anki.notes[note_id]["cards"][0]
        assert world.mock_anki.cards[card_id]["deckName"] == "TargetDeck"


def test_imp_run_delete_001_deletes_orphaned_anki_note(world: Any) -> None:
    """IMP-RUN-DELETE-001."""
    note_key = "imp-run-delete-001"
    note_id = world.add_qa_note(
        deck_name="DeleteDeck",
        question="Delete Q",
        answer="Delete A",
        note_key=note_key,
    )

    world.write_qa_deck("DeleteDeck", [])

    with world.db_session() as db:
        db.upsert_note_links([(note_key, note_id)])

        result = world.sync_import(db)

        assert_summary(
            result.summary, created=0, updated=0, moved=0, deleted=1, errors=0
        )
        assert note_id not in world.mock_anki.notes


def test_imp_run_delete_002_deleted_deck_file_removes_only_managed_notes(
    world: Any,
) -> None:
    note_key = "imp-run-delete-file-002"
    managed_note_id = world.add_qa_note(
        deck_name="DeletedFileDeck",
        question="Managed Q",
        answer="Managed A",
        note_key=note_key,
    )
    unmanaged_note_id = world.add_qa_note(
        deck_name="DeletedFileDeck",
        question="Unmanaged Q",
        answer="Unmanaged A",
        note_key=None,
    )
    deck_path = world.write_qa_deck(
        "DeletedFileDeck", [("Managed Q", "Managed A", note_key)]
    )
    deck_path.unlink()

    with world.db_session() as db:
        db.upsert_note_links([(note_key, managed_note_id)])
        db.upsert_deck(
            "DeletedFileDeck",
            world.mock_anki.decks["DeletedFileDeck"],
            md_path=deck_path.name,
        )

        result = world.sync_import(db)

        assert_summary(
            result.summary, created=0, updated=0, moved=0, deleted=1, errors=0
        )
        assert managed_note_id not in world.mock_anki.notes
        assert unmanaged_note_id in world.mock_anki.notes
        assert "DeletedFileDeck" in world.mock_anki.decks
        assert db.resolve_deck_id("DeletedFileDeck") is None


def test_imp_run_delete_003_deleted_deck_file_removes_empty_anki_deck(
    world: Any,
) -> None:
    note_key = "imp-run-delete-file-003"
    note_id = world.add_qa_note(
        deck_name="DeletedFileDeck",
        question="Managed Q",
        answer="Managed A",
        note_key=note_key,
    )
    deck_path = world.write_qa_deck(
        "DeletedFileDeck", [("Managed Q", "Managed A", note_key)]
    )
    deck_path.unlink()

    with world.db_session() as db:
        db.upsert_note_links([(note_key, note_id)])
        db.upsert_deck(
            "DeletedFileDeck",
            world.mock_anki.decks["DeletedFileDeck"],
            md_path=deck_path.name,
        )

        result = world.sync_import(db)

        assert_summary(
            result.summary, created=0, updated=0, moved=0, deleted=1, errors=0
        )
        assert note_id not in world.mock_anki.notes
        assert "DeletedFileDeck" not in world.mock_anki.decks
        assert db.resolve_deck_id("DeletedFileDeck") is None


def test_imp_run_protect_001_keeps_keyless_orphaned_anki_note(world: Any) -> None:
    """IMP-RUN-PROTECT-001."""
    note_id = world.add_qa_note(
        deck_name="ProtectDeck",
        question="Protected Q",
        answer="Protected A",
        note_key=None,
    )

    world.write_qa_deck("ProtectDeck", [])

    with world.db_session() as db:
        result = world.sync_import(db)

        assert_summary(
            result.summary, created=0, updated=0, moved=0, deleted=0, errors=0
        )
        assert note_id in world.mock_anki.notes
        assert len(result.protected_note_groups) == 1
        assert result.protected_note_groups[0].deck_name == "ProtectDeck"
        assert result.protected_note_groups[0].note_count == 1

        sync_result = next(
            sync for sync in result.results if sync.name == "ProtectDeck"
        )
        assert sync_result.protected_keyless_notes == 1


def test_imp_run_drift_001_recovers_missing_mapping_from_embedded_key(
    world: Any,
) -> None:
    """IMP-RUN-DRIFT-001."""
    note_key = "imp-run-drift-001"
    note_id = world.add_qa_note(
        deck_name="DriftDeck",
        question="Drift Q",
        answer="Drift A",
        note_key=note_key,
    )

    world.write_qa_deck("DriftDeck", [("Drift Q", "Drift A", note_key)])

    with world.db_session() as db:
        result = world.sync_import(db)

        assert_summary(result.summary, created=0, deleted=0, errors=0)
        assert len(world.mock_anki.notes) == 1
        assert db.resolve_note_ids([note_key]).get(note_key) == note_id


def test_imp_run_drift_002_stale_mapping_rebinds_without_duplicate(world: Any) -> None:
    """IMP-RUN-DRIFT-002."""
    note_key = "imp-run-drift-002"
    real_note_id = world.add_qa_note(
        deck_name="DriftDeck",
        question="Drift2 Q",
        answer="Drift2 A",
        note_key=note_key,
    )

    world.write_qa_deck("DriftDeck", [("Drift2 Q", "Drift2 A", note_key)])

    with world.db_session() as db:
        db.upsert_note_links([(note_key, 999999)])
        result = world.sync_import(db)

        assert_summary(result.summary, errors=0)
        assert len(world.mock_anki.notes) == 1
        assert db.resolve_note_ids([note_key]).get(note_key) == real_note_id


def test_imp_run_drift_004_stale_existing_mapping_does_not_hijack_wrong_note(
    world: Any,
) -> None:
    """IMP-RUN-DRIFT-004."""
    target_note_key = "imp-run-drift-004"
    wrong_note_key = "imp-run-drift-004-wrong"
    wrong_note_id = world.add_qa_note(
        deck_name="DriftDeck",
        question="Wrong Q",
        answer="Wrong A",
        note_key=wrong_note_key,
    )

    world.write_qa_deck("DriftDeck", [("Target Q", "Target A", target_note_key)])

    with world.db_session() as db:
        db.upsert_note_links([(target_note_key, wrong_note_id)])
        result = world.sync_import(db)

        assert_summary(
            result.summary, created=1, updated=0, moved=0, deleted=1, errors=0
        )
        assert wrong_note_id not in world.mock_anki.notes
        new_note_id = db.resolve_note_ids([target_note_key]).get(target_note_key)
        assert new_note_id is not None
        assert new_note_id != wrong_note_id
        assert (
            world.mock_anki.notes[new_note_id]["fields"]["Question"]["value"]
            == "Target Q"
        )
        assert (
            world.mock_anki.notes[new_note_id]["fields"]["Answer"]["value"]
            == "Target A"
        )


def test_imp_run_conflict_001_duplicate_note_keys_fail_fast(world: Any) -> None:
    """IMP-RUN-CONFLICT-001."""
    duplicate_note_key = "duplicate-key"

    world.write_qa_deck("DeckA", [("A", "A1", duplicate_note_key)])
    world.write_qa_deck("DeckB", [("B", "B1", duplicate_note_key)])

    with world.db_session() as db:
        with pytest.raises(ValueError, match="Duplicate note_key"):
            world.sync_import(db)


def test_imp_run_conflict_002_local_note_type_path_change_does_not_duplicate_key(
    world: Any,
) -> None:
    """A renamed compatible local note type converts the existing keyed Anki note."""
    note_key = "local-path-change-key"
    _copy_qa_note_type(world, "RenamedQA")
    shutil.rmtree(world.note_types_dir / "AnkiOpsQA")
    old_note_id = world.add_qa_note(
        deck_name="PathChangeDeck",
        question="Path changed Q",
        answer="Path changed A",
        note_key=note_key,
    )
    _write_explicit_qa_deck(world, "PathChangeDeck", "RenamedQA", note_key)

    with world.db_session() as db:
        db.upsert_note_links([(note_key, old_note_id)])
        result = world.sync_import(db)

    sync_result = result.results[0]
    assert sync_result.errors == []
    assert_summary(
        sync_result.summary,
        created=0,
        updated=0,
        converted=1,
        moved=0,
        deleted=0,
    )
    assert len(world.mock_anki.notes) == 1
    assert world.mock_anki.notes[old_note_id]["modelName"] == "RenamedQA"
    assert _ankiops_key_find_note_queries(world) == []


def test_imp_run_conflict_003_duplicate_ankiops_key_across_local_note_types_blocks(
    world: Any,
) -> None:
    """If a previous path edit already duplicated a key, import must stop."""
    note_key = "local-duplicate-key"
    _copy_qa_note_type(world, "RenamedQA")
    shutil.rmtree(world.note_types_dir / "AnkiOpsQA")
    old_note_id = world.add_qa_note(
        deck_name="PathChangeDeck",
        question="Old Q",
        answer="Old A",
        note_key=note_key,
    )
    world.mock_anki.add_note(
        "PathChangeDeck",
        "RenamedQA",
        {
            "Question": "New Q",
            "Answer": "New A",
            "AnkiOps Key": note_key,
        },
    )
    new_note_id = max(world.mock_anki.notes.keys())
    _write_explicit_qa_deck(world, "PathChangeDeck", "RenamedQA", note_key)

    with world.db_session() as db:
        db.upsert_note_links([(note_key, old_note_id)])
        with pytest.raises(ValueError, match=f"Duplicate AnkiOps Key '{note_key}'"):
            world.sync_import(db)

    assert old_note_id in world.mock_anki.notes
    assert new_note_id in world.mock_anki.notes


def test_imp_run_update_002_note_type_mismatch_records_error_and_skips_update(
    world: Any,
) -> None:
    """IMP-RUN-UPDATE-002."""
    note_key = "imp-run-type-mismatch-001"
    world.mock_anki.add_note(
        "MismatchDeck",
        "AnkiOpsCloze",
        {"Text": "{{c1::x}}", "AnkiOps Key": note_key},
    )
    note_id = max(world.mock_anki.notes.keys())

    world.write_qa_deck("MismatchDeck", [("Q mismatch", "A mismatch", note_key)])

    with world.db_session() as db:
        db.upsert_note_links([(note_key, note_id)])
        result = world.sync_import(db)

        assert len(result.results) == 1
        sync_res = result.results[0]
        assert len(sync_res.errors) == 1
        assert "Failed note type conversion" in sync_res.errors[0]
        assert "field names differ" in sync_res.errors[0]
        assert_summary(sync_res.summary, created=0, updated=0, moved=0, deleted=0)
        assert world.mock_anki.notes[note_id]["modelName"] == "AnkiOpsCloze"


def test_imp_run_drift_003_reports_untracked_anki_decks(world: Any) -> None:
    """IMP-RUN-DRIFT-003."""
    world.mock_anki.add_note(
        "AnkiOnlyDeck",
        "AnkiOpsQA",
        {"Question": "Only in Anki", "Answer": "A", "AnkiOps Key": "anki-only-key"},
    )
    note_id = max(world.mock_anki.notes.keys())

    with world.db_session() as db:
        result = world.sync_import(db)

        assert result.results == []
        assert len(result.untracked_decks) == 1
        untracked = result.untracked_decks[0]
        assert untracked.deck_name == "AnkiOnlyDeck"
        assert note_id in untracked.note_ids


def test_imp_fresh_create_002_literal_double_underscore_deck_name(world: Any) -> None:
    """IMP-FRESH-CREATE-002."""
    world.write_qa_deck("Literal__Deck", [("Q", "A", None)])

    with world.db_session() as db:
        result = world.sync_import(db)

        assert_summary(
            result.summary, created=1, updated=0, moved=0, deleted=0, errors=0
        )
        note_id = next(iter(world.mock_anki.notes.keys()))
        card_id = world.mock_anki.notes[note_id]["cards"][0]
        assert world.mock_anki.cards[card_id]["deckName"] == "Literal__Deck"
        assert "Literal::Deck" not in world.mock_anki.decks


def test_imp_fresh_create_003_display_math_is_not_shortened(world: Any) -> None:
    """IMP-FRESH-CREATE-003."""
    markdown = (
        r"\\[\sigma^2=\frac{1}{N} "
        r"\sum_{i=1}^N\left(x_i-\mu\right)^2\]"
    )
    expected = (
        r"\[\sigma^2=\frac{1}{N} "
        r"\sum_{i=1}^N\left(x_i-\mu\right)^2\]"
    )
    world.write_qa_deck("MathDeck", [("Math Q", markdown, None)])

    with world.db_session() as db:
        result = world.sync_import(db)

        assert_summary(
            result.summary, created=1, updated=0, moved=0, deleted=0, errors=0
        )
        note = next(iter(world.mock_anki.notes.values()))
        value = note["fields"]["Answer"]["value"]
        assert value == expected
        assert "<sup>" not in value


def test_imp_run_rename_001_tracks_deck_rename_from_markdown_filename(
    world: Any,
) -> None:
    """IMP-RUN-RENAME-001."""
    note_key = "imp-run-rename-001"
    note_id = world.add_qa_note(
        deck_name="OldDeck",
        question="Rename Q",
        answer="Rename A",
        note_key=note_key,
    )
    world.write_qa_deck("NewDeck", [("Rename Q", "Rename A", note_key)])

    with world.db_session() as db:
        db.upsert_note_links([(note_key, note_id)])
        db.upsert_deck("OldDeck", world.mock_anki.decks["OldDeck"])

        result = world.sync_import(db)

        assert_summary(
            result.summary, created=0, updated=0, moved=1, deleted=0, errors=0
        )
        assert all(deck.deck_name != "OldDeck" for deck in result.untracked_decks)
        assert db.resolve_deck_id("OldDeck") is None
        assert db.resolve_deck_id("NewDeck") == world.mock_anki.decks["NewDeck"]
        assert "OldDeck" not in world.mock_anki.decks
        card_id = world.mock_anki.notes[note_id]["cards"][0]
        assert world.mock_anki.cards[card_id]["deckName"] == "NewDeck"


def test_imp_run_rename_004_finalizes_persisted_unicode_sibling_rename(
    world: Any, caplog: Any
) -> None:
    """A real file rename drains and removes its persisted predecessor deck."""
    note_key = "imp-run-rename-004"
    old_deck = "Release Collab::Child — Déck Ω — Final"
    new_deck = "Release Collab::Child — Déck Ω — Verified"
    world.write_qa_deck(old_deck, [("Rename Q", "Rename A", note_key)])

    with world.db_session() as db:
        first_result = world.sync_import(db)
        assert_summary(
            first_result.summary, created=1, updated=0, moved=0, deleted=0, errors=0
        )
        note_id = db.resolve_note_ids([note_key])[note_key]
        old_deck_id = db.resolve_deck_id(old_deck)
        assert old_deck_id is not None

        world.deck_path(old_deck).rename(world.deck_path(new_deck))

        with caplog.at_level(logging.INFO, logger="ankiops.sync.to_anki"):
            result = world.sync_import(db)

        assert_summary(
            result.summary, created=0, updated=0, moved=1, deleted=0, errors=0
        )
        assert db.resolve_deck_id(old_deck) is None
        new_deck_id = db.resolve_deck_id(new_deck)
        assert new_deck_id is not None
        assert db.list_decks() == [
            (
                new_deck_id,
                new_deck,
                ".",
                str(world.deck_path(new_deck).relative_to(world.root)),
            )
        ]

    assert old_deck not in world.mock_anki.decks
    assert new_deck in world.mock_anki.decks
    card_id = world.mock_anki.notes[note_id]["cards"][0]
    assert world.mock_anki.cards[card_id]["deckName"] == new_deck
    assert (
        f"Deck renamed from markdown file: '{old_deck}' -> '{new_deck}'"
        in caplog.messages
    )


def test_imp_run_rename_005_does_not_recreate_absent_persisted_predecessor(
    world: Any,
) -> None:
    """A deleted placeholder never recreates an already-absent Anki deck."""
    note_key = "imp-run-rename-005"
    persisted_deck = "Release Collab::Child — Déck Ω — Verified"
    actual_deck = "Release Collab::Child — Déck Ω"
    target_deck = "Release Collab::Child — Déck Ω — Release"
    world.write_qa_deck(persisted_deck, [("Rename Q", "Rename A", note_key)])

    with world.db_session() as db:
        world.sync_import(db)
        note_id = db.resolve_note_ids([note_key])[note_key]
        card_id = world.mock_anki.notes[note_id]["cards"][0]

        world.deck_path(persisted_deck).rename(world.deck_path(target_deck))
        world.mock_anki.invoke("changeDeck", cards=[card_id], deck=actual_deck)
        world.mock_anki.invoke("deleteDecks", decks=[persisted_deck], cardsToo=True)
        assert persisted_deck not in world.mock_anki.decks

        result = world.sync_import(db)

        assert_summary(
            result.summary, created=0, updated=0, moved=1, deleted=0, errors=0
        )
        assert persisted_deck not in world.mock_anki.decks
        assert actual_deck not in world.mock_anki.decks
        assert target_deck in world.mock_anki.decks
        assert world.mock_anki.cards[card_id]["deckName"] == target_deck
        assert db.resolve_deck_id(persisted_deck) is None
        assert db.resolve_deck_id(target_deck) == world.mock_anki.decks[target_deck]


def test_imp_run_rename_002_keeps_untracked_old_deck_when_source_has_leftovers(
    world: Any,
) -> None:
    """IMP-RUN-RENAME-002."""
    moved_note_key = "imp-run-rename-002-moved"
    leftover_note_key = "imp-run-rename-002-leftover"

    moved_note_id = world.add_qa_note(
        deck_name="OldDeck",
        question="Moved Q",
        answer="Moved A",
        note_key=moved_note_key,
    )
    leftover_note_id = world.add_qa_note(
        deck_name="OldDeck",
        question="Leftover Q",
        answer="Leftover A",
        note_key=leftover_note_key,
    )

    world.write_qa_deck("NewDeck", [("Moved Q", "Moved A", moved_note_key)])

    with world.db_session() as db:
        old_deck_id = world.mock_anki.decks["OldDeck"]
        db.upsert_note_links(
            [(moved_note_key, moved_note_id), (leftover_note_key, leftover_note_id)]
        )
        db.upsert_deck("OldDeck", old_deck_id)

        result = world.sync_import(db)

        assert_summary(
            result.summary, created=0, updated=0, moved=1, deleted=0, errors=0
        )
        old_untracked = next(
            (deck for deck in result.untracked_decks if deck.deck_name == "OldDeck"),
            None,
        )
        assert old_untracked is not None
        assert moved_note_id not in old_untracked.note_ids
        assert leftover_note_id in old_untracked.note_ids

        assert db.resolve_deck_id("OldDeck") == old_deck_id
        assert db.resolve_deck_id("NewDeck") == world.mock_anki.decks["NewDeck"]

        moved_card_id = world.mock_anki.notes[moved_note_id]["cards"][0]
        assert world.mock_anki.cards[moved_card_id]["deckName"] == "NewDeck"


def test_imp_run_rename_003_keeps_old_deck_with_unmanaged_card(world: Any) -> None:
    note_key = "imp-run-rename-003-moved"
    moved_note_id = world.add_qa_note(
        deck_name="OldDeck",
        question="Moved Q",
        answer="Moved A",
        note_key=note_key,
    )
    world.add_anki_note(
        deck_name="OldDeck",
        note_type="OutsideAnkiOps",
        fields={"Front": "Unmanaged"},
    )
    world.write_qa_deck("NewDeck", [("Moved Q", "Moved A", note_key)])

    with world.db_session() as db:
        db.upsert_note_links([(note_key, moved_note_id)])
        db.upsert_deck("OldDeck", world.mock_anki.decks["OldDeck"])

        world.sync_import(db)

        assert "OldDeck" in world.mock_anki.decks


def test_imp_run_move_002_ignores_source_deck_emptied_by_moves(world: Any) -> None:
    """IMP-RUN-MOVE-002."""
    moved_note_key = "imp-run-move-002-moved"
    existing_note_key = "imp-run-move-002-existing"

    moved_note_id = world.add_qa_note(
        deck_name="Personen",
        question="Moved Q",
        answer="Moved A",
        note_key=moved_note_key,
    )
    existing_note_id = world.add_qa_note(
        deck_name="Geschichte",
        question="Existing Q",
        answer="Existing A",
        note_key=existing_note_key,
    )

    world.write_qa_deck(
        "Geschichte",
        [
            ("Existing Q", "Existing A", existing_note_key),
            ("Moved Q", "Moved A", moved_note_key),
        ],
    )

    with world.db_session() as db:
        db.upsert_note_links([(moved_note_key, moved_note_id)])
        db.upsert_note_links([(existing_note_key, existing_note_id)])

        result = world.sync_import(db)

        assert result.summary.moved == 1
        assert result.summary.errors == 0
        assert all(deck.deck_name != "Personen" for deck in result.untracked_decks)

        card_id = world.mock_anki.notes[moved_note_id]["cards"][0]
        assert world.mock_anki.cards[card_id]["deckName"] == "Geschichte"
