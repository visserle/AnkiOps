"""Tests for LLM task planning."""

from __future__ import annotations

from typing import Any

import pytest

from ankiops.collection import LLM_DB_FILENAME
from ankiops.git import GitRepository
from ankiops.llm.planning import (
    build_note_request_payload,
    materialize_task_context,
    plan_task,
)
from ankiops.llm.tasks import FieldAccess
from ankiops.sync.state import SyncState
from tests.support.deck_files import DeckFileHarness


def _init_collection_db(collection_root: Any) -> Any:
    db = SyncState.open(collection_root)
    try:
        db.set_profile_name("test")
    finally:
        db.close()


def _eject_note_types(collection_root: Any) -> Any:
    _init_collection_db(collection_root)
    DeckFileHarness().eject_default_note_types(collection_root / "note_types")


def test_plan_task_summarizes_scope_surface_and_does_not_persist(
    llm_collection: Any,
    write_file: Any,
) -> None:
    _eject_note_types(llm_collection)
    write_file(
        llm_collection / "Deck.md",
        """
        <!-- note_key: nk-1 -->
        Q: broken question
        A: answer
        E: book
        AI: private

        ---

        <!-- note_key: nk-2 -->
        <!-- note_type: AnkiOpsChoice -->
        Q: pick one
        C1: yes
        C2: no
        A: 1
        AI: private

        ---

        <!-- note_key: nk-3 -->
        Q: another broken question
        A: another answer
        E: article
        AI: private
        """,
    )
    write_file(llm_collection / "llm/references/reference.txt", "Reference material")
    write_file(
        llm_collection / "llm/grammar.yaml",
        """
        model: test
        system_prompt: |
          You are a strict editor.
        user_prompt: |
          Fix grammar.
        input_files:
          - references/reference.txt
        request:
          max_notes_per_request: 4
        fields:
          default_access: editable
          read_only:
            "AnkiOpsChoice": ["Answer"]
          hidden:
            "*": ["AI Notes"]
        """,
    )

    plan = plan_task(collection_root=llm_collection, task_name="grammar")

    assert plan.task_name == "grammar"
    assert plan.summary.decks_seen == 1
    assert plan.summary.decks_matched == 1
    assert plan.summary.notes_seen == 3
    assert plan.summary.eligible == 3
    assert plan.requests_estimate == 2
    assert plan.input_file_paths == (
        str((llm_collection / "llm/references/reference.txt").resolve()),
    )
    assert plan.input_tokens_estimate > 0
    expected_cost = plan.model.estimate_cost(
        input_tokens=plan.input_tokens_estimate,
        output_tokens=plan.input_tokens_estimate,
    )
    assert expected_cost is not None
    assert plan.format_cost_estimate() == expected_cost.format()
    assert "<system>\nYou are a strict editor.\n</system>" in plan.format_full_prompt()

    surface_by_type = {surface.note_type: surface for surface in plan.field_surface}
    assert "AI Notes" in surface_by_type["AnkiOpsQA"].hidden_fields
    assert "Answer" in surface_by_type["AnkiOpsChoice"].read_only_fields
    assert surface_by_type["AnkiOpsQA"].tag_access is FieldAccess.HIDDEN
    assert not (llm_collection / "llm" / LLM_DB_FILENAME).exists()


def test_plan_task_filters_by_any_managed_flag_without_sending_flags(
    llm_collection: Any,
    write_file: Any,
) -> None:
    _eject_note_types(llm_collection)
    write_file(
        llm_collection / "Deck.md",
        """
        <!-- note_key: nk-1 -->
        <!-- flags: {"Card 1": 2} -->
        Q: flagged two
        A: answer

        ---

        <!-- note_key: nk-2 -->
        <!-- note_type: AnkiOpsCloze -->
        <!-- flags: {"Cloze::c2": 4} -->
        T: Card one {{c1::alpha}} and card two {{c2::beta}}

        ---

        <!-- note_key: nk-3 -->
        <!-- flags: {"Card 1": 1} -->
        Q: other color
        A: answer

        ---

        <!-- note_key: nk-4 -->
        Q: unmanaged
        A: answer
        """,
    )
    write_file(
        llm_collection / "llm/flagged.yaml",
        """
        model: test
        system_prompt: Select flagged notes.
        user_prompt: Review the note.
        flags: [2, 4]
        request:
          max_notes_per_request: 2
        """,
    )

    plan = plan_task(collection_root=llm_collection, task_name="flagged")
    context = materialize_task_context(
        collection_root=llm_collection,
        task_name="flagged",
        model_override=None,
        deck_override=None,
    )
    first_payload = context.discovery_snapshot.items[0].payload

    assert plan.card_flag_filter == (2, 4)
    assert plan.card_flag_matches == 2
    assert plan.summary.notes_seen == 4
    assert plan.summary.eligible == 2
    assert plan.requests_estimate == 2
    assert first_payload is not None
    assert "flags" not in build_note_request_payload(first_payload)


def test_plan_task_flag_zero_filter_requires_managed_metadata(
    llm_collection: Any,
    write_file: Any,
) -> None:
    _eject_note_types(llm_collection)
    write_file(
        llm_collection / "Deck.md",
        """
        <!-- note_key: nk-managed-clear -->
        <!-- flags: {} -->
        Q: explicitly clear
        A: answer

        ---

        <!-- note_key: nk-unmanaged -->
        Q: no flag metadata
        A: answer

        ---

        <!-- note_key: nk-other-color -->
        <!-- flags: {"Card 1": 2} -->
        Q: flagged
        A: answer
        """,
    )
    write_file(
        llm_collection / "llm/unflagged.yaml",
        """
        model: test
        system_prompt: Select explicitly managed unflagged notes.
        user_prompt: Review the note.
        flags: [0]
        request:
          max_notes_per_request: 1
        """,
    )

    plan = plan_task(collection_root=llm_collection, task_name="unflagged")

    assert plan.card_flag_matches == 1
    assert plan.summary.eligible == 1


def test_plan_task_rejects_missing_note_key_before_discovery(
    llm_collection: Any,
    write_file: Any,
) -> None:
    _eject_note_types(llm_collection)
    write_file(
        llm_collection / "Deck.md",
        """
        Q: draft
        A: answer
        """,
    )
    write_file(
        llm_collection / "llm/grammar.yaml",
        """
        model: test
        system_prompt: system
        user_prompt: Fix grammar.
        request:
          max_notes_per_request: 4
        fields:
          default_access: editable
        """,
    )

    with pytest.raises(ValueError, match="LLM tasks require note_key metadata"):
        plan_task(collection_root=llm_collection, task_name="grammar")

    assert not (llm_collection / "llm" / LLM_DB_FILENAME).exists()


def test_plan_task_summarizes_autotagger_tag_surface_and_skips_contextless_notes(
    llm_collection: Any,
    write_file: Any,
) -> None:
    _eject_note_types(llm_collection)
    write_file(
        llm_collection / "Deck.md",
        """
        <!-- note_key: qa-1 -->
        <!-- tags: old -->
        Q: What?
        A: That.
        E: book

        ---

        <!-- note_key: cloze-1 -->
        <!-- note_type: AnkiOpsCloze -->
        T: {{c1::Cloze}} text
        E: article

        ---

        <!-- note_key: rev-1 -->
        <!-- note_type: AnkiOpsReversed -->
        <!-- tags: old -->
        F: front
        B: back
        """,
    )
    write_file(
        llm_collection / "llm/autotagger.yaml",
        """
        model: test
        system_prompt: system
        user_prompt: Tag the note.
        fields:
          default_access: hidden
          read_only:
            "*": ["Text", "Question", "Answer"]
        tags: editable
        request:
          max_notes_per_request: 4
        """,
    )

    plan = plan_task(collection_root=llm_collection, task_name="autotagger")

    assert plan.summary.notes_seen == 3
    assert plan.summary.eligible == 2
    assert plan.summary.skipped == 1
    assert plan.requests_estimate == 2
    surface_by_type = {surface.note_type: surface for surface in plan.field_surface}
    assert surface_by_type["AnkiOpsQA"].tag_access is FieldAccess.EDITABLE
    assert surface_by_type["AnkiOpsCloze"].tag_access is FieldAccess.EDITABLE
    assert surface_by_type["AnkiOpsReversed"].tag_access is FieldAccess.EDITABLE
    assert surface_by_type["AnkiOpsQA"].read_only_fields == ["Question", "Answer"]
    assert surface_by_type["AnkiOpsCloze"].read_only_fields == ["Text"]
    assert surface_by_type["AnkiOpsReversed"].candidate_notes == 0


def test_plan_task_discovers_collab_notes_with_sources(
    llm_collection: Any, write_file: Any
) -> None:
    _init_collection_db(llm_collection)
    fs = DeckFileHarness()
    fs.eject_default_note_types(llm_collection / "note_types")
    collab_root = llm_collection / "collab" / "owner" / "repo"
    fs.eject_default_note_types(collab_root / "note_types")
    GitRepository(collab_root).init_repo()
    write_file(
        llm_collection / "Local.md",
        """
        <!-- note_key: local-1 -->
        Q: local question
        A: local answer
        """,
    )
    write_file(
        collab_root / "Collab.md",
        """
        <!-- note_key: collab-1 -->
        Q: collab question
        A: collab answer
        """,
    )
    write_file(
        llm_collection / "llm/grammar.yaml",
        """
        model: test
        system_prompt: system
        user_prompt: Fix grammar.
        request:
          max_notes_per_request: 4
        fields:
          default_access: editable
          read_only:
            "*AnkiOpsQA": ["Answer"]
        """,
    )

    plan = plan_task(collection_root=llm_collection, task_name="grammar")

    surface = {(item.source, item.note_type): item for item in plan.field_surface}
    assert ("local", "AnkiOpsQA") in surface
    assert ("owner/repo", "collab/owner/repo/AnkiOpsQA") in surface
    assert surface[("local", "AnkiOpsQA")].candidate_notes == 1
    assert surface[("owner/repo", "collab/owner/repo/AnkiOpsQA")].candidate_notes == 1


def test_plan_task_allows_note_type_access_rule_absent_from_deck_scope(
    llm_collection: Any,
    write_file: Any,
) -> None:
    _eject_note_types(llm_collection)
    write_file(
        llm_collection / "Psychotherapie__Stoerungen.md",
        """
        <!-- note_key: qa-1 -->
        Q: question
        A: answer
        E: source
        AI: private
        """,
    )
    write_file(
        llm_collection / "llm/grammar.yaml",
        """
        model: test
        system_prompt: system
        user_prompt: Fix grammar.
        request:
          max_notes_per_request: 4
        fields:
          default_access: editable
          hidden:
            "*": ["AI Notes"]
            "AnkiOpsImageOcclusion": ["*"]
          read_only:
            "AnkiOpsChoice": ["Answer"]
        """,
    )

    plan = plan_task(
        collection_root=llm_collection,
        task_name="grammar",
        deck_override="Psychotherapie::Stoerungen",
    )

    assert plan.summary.decks_seen == 1
    assert plan.summary.decks_matched == 1
    assert plan.summary.notes_seen == 1
    assert plan.summary.eligible == 1
    assert plan.requests_estimate == 1
    surface_by_type = {surface.note_type: surface for surface in plan.field_surface}
    assert set(surface_by_type) == {"AnkiOpsQA"}
    assert "AI Notes" in surface_by_type["AnkiOpsQA"].hidden_fields
