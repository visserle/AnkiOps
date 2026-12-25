"""Collection serialization round-trip tests."""

from __future__ import annotations

from typing import Any

import pytest

from ankiops.collection import deck_name_to_file_stem
from ankiops.git import GitRepository
from ankiops.interchange import (
    deserialize,
    deserialize_from_file,
    serialize,
    serialize_to_file,
)
from ankiops.sync.state import SyncState


def _set_collection_paths(monkeypatch: Any, collection_root: Any) -> Any:
    monkeypatch.setattr(
        "ankiops.collection.get_collection_root", lambda: collection_root
    )
    monkeypatch.setattr(
        "ankiops.interchange.get_collection_root",
        lambda: collection_root,
    )


def _init_collection(collection_root: Any, fs: Any) -> Any:
    db = SyncState.open(collection_root)
    try:
        db.set_profile_name("test")
    finally:
        db.close()

    note_types_dir = collection_root / "note_types"
    fs.eject_default_note_types(note_types_dir)
    return note_types_dir


def _serialized_deck(
    *,
    source: Any = "local",
    name: Any = "TestDeck",
    note_key: Any = "nk-1",
    note_type: Any = "AnkiOpsQA",
    fields: Any = None,
    tags: Any = None,
    flags: Any = None,
) -> Any:
    note = {
        "note_key": note_key,
        "note_type": note_type,
        "fields": fields or {"Question": "Q", "Answer": "A"},
        "tags": [] if tags is None else tags,
    }
    if flags is not None:
        note["flags"] = flags
    return {"source": source, "name": name, "notes": [note]}


@pytest.fixture
def collection(tmp_path: Any, fs: Any, monkeypatch: Any) -> Any:
    """Create a minimal collection with DB, note types, and one deck file."""
    _set_collection_paths(monkeypatch, tmp_path)
    _init_collection(tmp_path, fs)

    (tmp_path / f"{deck_name_to_file_stem('TestDeck')}.md").write_text(
        (
            "<!-- note_key: nk-1 -->\n"
            "Q: What is 2+2?\n"
            "A: 4\n\n"
            "---\n\n"
            "<!-- note_key: nk-2 -->\n"
            "Q: What is 3+3?\n"
            "A: 6"
        ),
        encoding="utf-8",
    )
    return tmp_path


def test_basic_serialize(collection: Any, tmp_path: Any, monkeypatch: Any) -> None:
    _set_collection_paths(monkeypatch, collection)
    output = tmp_path / "out.json"
    result = serialize_to_file(collection, output)

    assert len(result["decks"]) == 1
    assert result["decks"][0]["source"] == "local"
    assert len(result["decks"][0]["notes"]) == 2
    assert result["decks"][0]["notes"][0]["note_key"] == "nk-1"


def test_in_memory_serialize(collection: Any, monkeypatch: Any) -> None:
    _set_collection_paths(monkeypatch, collection)
    result = serialize(collection)

    assert len(result["decks"]) == 1
    assert result["decks"][0]["source"] == "local"
    assert len(result["decks"][0]["notes"]) == 2
    assert result["decks"][0]["notes"][1]["note_key"] == "nk-2"
    assert "flags" not in result["decks"][0]["notes"][0]


def test_serialize_includes_managed_flags(collection: Any, monkeypatch: Any) -> None:
    _set_collection_paths(monkeypatch, collection)
    deck_file = collection / f"{deck_name_to_file_stem('TestDeck')}.md"
    deck_file.write_text(
        deck_file.read_text(encoding="utf-8").replace(
            "<!-- note_key: nk-1 -->",
            '<!-- note_key: nk-1 -->\n<!-- flags: {"Card 1": 2} -->',
            1,
        ),
        encoding="utf-8",
    )

    result = serialize(collection)

    assert result["decks"][0]["notes"][0]["flags"] == {"Card 1": 2}
    assert "flags" not in result["decks"][0]["notes"][1]


def test_serialize_includes_tags(collection: Any, monkeypatch: Any) -> None:
    _set_collection_paths(monkeypatch, collection)
    deck_file = collection / f"{deck_name_to_file_stem('TestDeck')}.md"
    deck_file.write_text(
        deck_file.read_text(encoding="utf-8").replace(
            "<!-- note_key: nk-1 -->",
            "<!-- note_key: nk-1 -->\n<!-- tags: z high-yield -->",
            1,
        ),
        encoding="utf-8",
    )

    result = serialize(collection)

    assert result["decks"][0]["notes"][0]["tags"] == ["high-yield", "z"]


def test_serialize_includes_collab_sources_and_ignores_reserved_docs(
    collection: Any, fs: Any, monkeypatch: Any
) -> None:
    _set_collection_paths(monkeypatch, collection)
    (collection / "README.md").write_text(
        "Q: local docs\nA: local docs",
        encoding="utf-8",
    )
    collab_root = collection / "collab" / "owner" / "repo"
    fs.eject_default_note_types(collab_root / "note_types")
    GitRepository(collab_root).init_repo()
    (collab_root / "README.md").write_text("# docs", encoding="utf-8")
    (collab_root / "LICENSE.md").write_text("# license", encoding="utf-8")
    (collab_root / "CHANGELOG.md").write_text("# changes", encoding="utf-8")
    (collab_root / "_draft.md").write_text(
        "<!-- note_key: draft -->\nQ: draft\nA: draft",
        encoding="utf-8",
    )
    (collab_root / "Collab.md").write_text(
        "<!-- note_key: collab-1 -->\nQ: collab question\nA: collab answer",
        encoding="utf-8",
    )

    result = serialize(collection)

    decks = {(deck["source"], deck["name"]): deck for deck in result["decks"]}
    assert ("local", "TestDeck") in decks
    assert ("local", "README") not in decks
    assert ("owner/repo", "Collab") in decks
    assert ("owner/repo", "README") not in decks
    assert ("owner/repo", "_draft") in decks
    collab_note = decks[("owner/repo", "Collab")]["notes"][0]
    assert collab_note["note_type"] == "collab/owner/repo/AnkiOpsQA"


def test_serialize_orders_local_before_sorted_collab_sources(
    collection: Any, fs: Any, monkeypatch: Any
) -> None:
    _set_collection_paths(monkeypatch, collection)
    collab_b = collection / "collab" / "z-owner" / "deck"
    collab_a = collection / "collab" / "a-owner" / "deck"
    fs.eject_default_note_types(collab_b / "note_types")
    fs.eject_default_note_types(collab_a / "note_types")
    GitRepository(collab_b).init_repo()
    GitRepository(collab_a).init_repo()
    (collab_b / "B.md").write_text(
        "<!-- note_key: collab-b -->\nQ: b\nA: b",
        encoding="utf-8",
    )
    (collab_a / "A.md").write_text(
        "<!-- note_key: collab-a -->\nQ: a\nA: a",
        encoding="utf-8",
    )

    result = serialize(collection)

    assert [(deck["source"], deck["name"]) for deck in result["decks"]] == [
        ("local", "TestDeck"),
        ("a-owner/deck", "A"),
        ("z-owner/deck", "B"),
    ]


def test_serialize_global_validation_rejects_duplicate_deck_names(
    collection: Any, fs: Any, monkeypatch: Any
) -> None:
    _set_collection_paths(monkeypatch, collection)
    collab_root = collection / "collab" / "owner" / "repo"
    fs.eject_default_note_types(collab_root / "note_types")
    GitRepository(collab_root).init_repo()
    (collab_root / "TestDeck.md").write_text(
        "<!-- note_key: collab-1 -->\nQ: collab question\nA: collab answer",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Duplicate deck name 'TestDeck'"):
        serialize(collection)


def test_serialize_global_validation_rejects_duplicate_note_keys(
    collection: Any, monkeypatch: Any
) -> None:
    _set_collection_paths(monkeypatch, collection)
    (collection / "OtherDeck.md").write_text(
        "<!-- note_key: nk-1 -->\nQ: duplicate\nA: duplicate",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Duplicate note_key 'nk-1'"):
        serialize(collection)


def test_serialize_global_validation_allows_missing_note_keys(
    collection: Any, monkeypatch: Any
) -> None:
    _set_collection_paths(monkeypatch, collection)
    (collection / "MissingKey.md").write_text(
        "Q: missing key\nA: missing key",
        encoding="utf-8",
    )

    result = serialize(collection)

    missing_deck = next(
        deck for deck in result["decks"] if deck["name"] == "MissingKey"
    )
    assert missing_deck["notes"][0]["note_key"] is None


def test_serialize_single_deck_includes_subdecks_by_default(
    collection: Any, monkeypatch: Any
) -> None:
    _set_collection_paths(monkeypatch, collection)

    (collection / f"{deck_name_to_file_stem('TestDeck::Child')}.md").write_text(
        ("<!-- note_key: nk-child-1 -->\nQ: Child question\nA: Child answer"),
        encoding="utf-8",
    )
    (collection / f"{deck_name_to_file_stem('OtherDeck')}.md").write_text(
        ("<!-- note_key: nk-other-1 -->\nQ: Other question\nA: Other answer"),
        encoding="utf-8",
    )

    result = serialize(collection, deck="TestDeck")

    deck_names = {deck["name"] for deck in result["decks"]}
    assert deck_names == {"TestDeck", "TestDeck::Child"}


def test_serialize_single_deck_excludes_subdecks_with_no_subdecks(
    collection: Any, monkeypatch: Any
) -> None:
    _set_collection_paths(monkeypatch, collection)

    (collection / f"{deck_name_to_file_stem('TestDeck::Child')}.md").write_text(
        ("<!-- note_key: nk-child-1 -->\nQ: Child question\nA: Child answer"),
        encoding="utf-8",
    )

    result = serialize(
        collection,
        deck="TestDeck",
        no_subdecks=True,
    )

    assert [deck["name"] for deck in result["decks"]] == ["TestDeck"]


def test_serialize_to_file_accepts_deck_scope(
    collection: Any, tmp_path: Any, monkeypatch: Any
) -> None:
    _set_collection_paths(monkeypatch, collection)

    (collection / f"{deck_name_to_file_stem('TestDeck::Child')}.md").write_text(
        ("<!-- note_key: nk-child-1 -->\nQ: Child question\nA: Child answer"),
        encoding="utf-8",
    )

    output = tmp_path / "scoped.json"
    result = serialize_to_file(
        collection,
        output,
        deck="TestDeck",
        no_subdecks=True,
    )

    assert [deck["name"] for deck in result["decks"]] == ["TestDeck"]


def test_serialize_validates_whole_collection_before_deck_scope(
    collection: Any, monkeypatch: Any
) -> None:
    _set_collection_paths(monkeypatch, collection)
    (collection / "OtherDeck.md").write_text(
        "<!-- note_key: nk-1 -->\nQ: duplicate outside scope\nA: duplicate",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Duplicate note_key 'nk-1'"):
        serialize(collection, deck="TestDeck", no_subdecks=True)


def test_serialize_fails_fast_on_parsing_error_by_default(
    collection: Any, monkeypatch: Any
) -> None:
    _set_collection_paths(monkeypatch, collection)

    broken_name = f"{deck_name_to_file_stem('BrokenDeck')}.md"
    broken_file = collection / broken_name
    broken_file.write_text("Q: Broken", encoding="utf-8")

    import ankiops.interchange as interchange

    original_read = getattr(interchange, "read_deck_file")

    def _fake_read_deck_file(
        md_file: Any, *, note_types: Any, context_root: Any = None
    ) -> Any:
        if md_file.name == broken_name:
            raise ValueError("synthetic parse failure")
        return original_read(md_file, note_types=note_types, context_root=context_root)

    monkeypatch.setattr(
        interchange,
        "read_deck_file",
        _fake_read_deck_file,
    )

    with pytest.raises(
        ValueError,
        match=f"Error parsing local:{broken_name}: synthetic parse failure",
    ):
        serialize(collection)


def test_roundtrip(collection: Any, tmp_path: Any, fs: Any, monkeypatch: Any) -> None:
    """Serialize then deserialize should preserve deck note content."""
    _set_collection_paths(monkeypatch, collection)

    json_file = tmp_path / "export.json"
    serialize_to_file(collection, json_file)

    fresh_dir = tmp_path / "fresh"
    fresh_dir.mkdir()
    _set_collection_paths(monkeypatch, fresh_dir)
    _init_collection(fresh_dir, fs)

    deserialize_from_file(json_file, overwrite=True)

    md_files = list(fresh_dir.glob("*.md"))
    assert len(md_files) == 1
    content = md_files[0].read_text(encoding="utf-8")
    assert "What is 2+2?" in content
    assert "What is 3+3?" in content


def test_roundtrip_in_memory(
    collection: Any, tmp_path: Any, fs: Any, monkeypatch: Any
) -> None:
    _set_collection_paths(monkeypatch, collection)

    serialized_data = serialize(collection)

    fresh_dir = tmp_path / "fresh-in-memory"
    fresh_dir.mkdir()
    _set_collection_paths(monkeypatch, fresh_dir)
    _init_collection(fresh_dir, fs)

    deserialize(
        serialized_data,
        collection_root=fresh_dir,
        overwrite=True,
    )

    md_files = list(fresh_dir.glob("*.md"))
    assert len(md_files) == 1
    content = md_files[0].read_text(encoding="utf-8")
    assert "What is 2+2?" in content
    assert "What is 3+3?" in content


def test_roundtrip_preserves_tags(
    collection: Any, tmp_path: Any, fs: Any, monkeypatch: Any
) -> None:
    _set_collection_paths(monkeypatch, collection)
    deck_file = collection / f"{deck_name_to_file_stem('TestDeck')}.md"
    deck_file.write_text(
        deck_file.read_text(encoding="utf-8").replace(
            "<!-- note_key: nk-1 -->",
            "<!-- note_key: nk-1 -->\n<!-- tags: z high-yield -->",
            1,
        ),
        encoding="utf-8",
    )

    serialized_data = serialize(collection)

    fresh_dir = tmp_path / "fresh-tags"
    fresh_dir.mkdir()
    _set_collection_paths(monkeypatch, fresh_dir)
    _init_collection(fresh_dir, fs)

    deserialize(
        serialized_data,
        collection_root=fresh_dir,
        overwrite=True,
    )

    md_files = list(fresh_dir.glob("*.md"))
    assert len(md_files) == 1
    content = md_files[0].read_text(encoding="utf-8")
    assert "<!-- tags: high-yield z -->" in content


def test_roundtrip_preserves_flags_and_empty_managed_maps(
    collection: Any, tmp_path: Any, fs: Any, monkeypatch: Any
) -> None:
    _set_collection_paths(monkeypatch, collection)
    deck_file = collection / f"{deck_name_to_file_stem('TestDeck')}.md"
    content = deck_file.read_text(encoding="utf-8")
    content = content.replace(
        "<!-- note_key: nk-1 -->",
        '<!-- note_key: nk-1 -->\n<!-- flags: {"Card 1": 2} -->',
        1,
    )
    content = content.replace(
        "<!-- note_key: nk-2 -->",
        "<!-- note_key: nk-2 -->\n<!-- flags: {} -->",
        1,
    )
    deck_file.write_text(content, encoding="utf-8")

    serialized_data = serialize(collection)
    notes = serialized_data["decks"][0]["notes"]
    assert notes[0]["flags"] == {"Card 1": 2}
    assert notes[1]["flags"] == {}
    fresh_dir = tmp_path / "fresh-flags"
    fresh_dir.mkdir()
    _set_collection_paths(monkeypatch, fresh_dir)
    _init_collection(fresh_dir, fs)
    deserialize(serialized_data, collection_root=fresh_dir, overwrite=True)

    output = (fresh_dir / "TestDeck.md").read_text(encoding="utf-8")
    assert '<!-- flags: {"Card 1": 2} -->' in output
    assert "<!-- flags: {} -->" in output


def test_deserialize_requires_initialized_collection(tmp_path: Any, fs: Any) -> None:
    note_types_dir = tmp_path / "note_types"
    fs.eject_default_note_types(note_types_dir)

    with pytest.raises(ValueError, match="Not an initialized AnkiOps collection"):
        deserialize(
            {"decks": [_serialized_deck()]},
            collection_root=tmp_path,
            overwrite=True,
        )


@pytest.mark.parametrize(
    ("data", "message"),
    [
        (
            {"decks": [{"name": "Deck", "notes": []}]},
            "missing required source",
        ),
        (
            {"decks": [_serialized_deck(source="collab/missing/repo")]},
            "unknown source 'collab/missing/repo'",
        ),
        (
            {"decks": [_serialized_deck(note_type="MissingType")]},
            "unknown note_type 'MissingType'",
        ),
        (
            {"decks": [_serialized_deck(note_key="")]},
            "note_key must be a non-empty string or null",
        ),
        (
            {
                "decks": [
                    {
                        "source": "local",
                        "name": "Deck",
                        "notes": [
                            {
                                "note_type": "AnkiOpsQA",
                                "fields": {"Question": "Q", "Answer": "A"},
                                "tags": [],
                            }
                        ],
                    }
                ]
            },
            "missing required note_key field",
        ),
        (
            {
                "decks": [
                    _serialized_deck(name="Deck", note_key="nk-1"),
                    _serialized_deck(name="Deck", note_key="nk-2"),
                ]
            },
            "Duplicate deck name 'Deck'",
        ),
        (
            {
                "decks": [
                    _serialized_deck(name="Deck", note_key="nk-1"),
                    _serialized_deck(name="Other", note_key="nk-1"),
                ]
            },
            "Duplicate note_key 'nk-1'",
        ),
        (
            {
                "decks": [
                    _serialized_deck(fields={"Question": 123, "Answer": "A"}),
                ]
            },
            "field 'Question' must be a string",
        ),
        (
            {
                "decks": [
                    _serialized_deck(tags=["ok", 123]),
                ]
            },
            "tags must contain only strings",
        ),
        (
            {"decks": [_serialized_deck(flags=[2])]},
            "flags must be an object",
        ),
        (
            {"decks": [_serialized_deck(flags={"Card 1": True})]},
            "invalid flags: Card flag for 'Card 1' must be an integer",
        ),
        (
            {"decks": [_serialized_deck(flags={"Unknown": 2})]},
            "Unknown flag key 'Unknown'",
        ),
    ],
)
def test_deserialize_rejects_invalid_data_before_writes(
    tmp_path: Any, fs: Any, data: Any, message: Any
) -> None:
    _init_collection(tmp_path, fs)

    with pytest.raises(ValueError, match=message):
        deserialize(
            data,
            collection_root=tmp_path,
            overwrite=True,
        )

    assert not list(tmp_path.glob("*.md"))


def test_deserialize_accepts_null_note_key(tmp_path: Any, fs: Any) -> None:
    _init_collection(tmp_path, fs)

    deserialize(
        {"decks": [_serialized_deck(name="DraftDeck", note_key=None)]},
        collection_root=tmp_path,
        overwrite=True,
    )

    content = (tmp_path / "DraftDeck.md").read_text(encoding="utf-8")
    assert "<!-- note_key:" not in content
    assert "<!-- note_type: AnkiOpsQA -->" in content
    assert "Q: Q" in content


def test_deserialize_writes_final_newline(tmp_path: Any, fs: Any) -> None:
    _init_collection(tmp_path, fs)

    deserialize(
        {"decks": [_serialized_deck(name="NewlineDeck", note_key="nk-newline")]},
        collection_root=tmp_path,
        overwrite=True,
    )

    assert (tmp_path / "NewlineDeck.md").read_text(encoding="utf-8") == (
        "<!-- note_key: nk-newline -->\n<!-- note_type: AnkiOpsQA -->\nQ: Q\nA: A\n"
    )


def test_deserialize_rejects_collab_source_with_missing_note_types(
    tmp_path: Any, fs: Any
) -> None:
    _init_collection(tmp_path, fs)
    collab_root = tmp_path / "collab" / "owner" / "repo"
    collab_root.mkdir(parents=True)
    GitRepository(collab_root).init_repo()

    with pytest.raises(ValueError, match="note_types/ cannot be loaded"):
        deserialize(
            {
                "decks": [
                    _serialized_deck(
                        source="owner/repo",
                        name="Collab",
                        note_type="collab/owner/repo/AnkiOpsQA",
                    )
                ]
            },
            collection_root=tmp_path,
            overwrite=True,
        )

    assert not (tmp_path / "collab" / "owner" / "repo" / "Collab.md").exists()


def test_deserialize_writes_local_and_collab_decks_to_owning_sources(
    tmp_path: Any, fs: Any
) -> None:
    _init_collection(tmp_path, fs)
    collab_root = tmp_path / "collab" / "owner" / "repo"
    fs.eject_default_note_types(collab_root / "note_types")
    GitRepository(collab_root).init_repo()

    deserialize(
        {
            "decks": [
                _serialized_deck(name="LocalDeck", note_key="local-1"),
                _serialized_deck(
                    source="owner/repo",
                    name="CollabDeck",
                    note_key="collab-1",
                    note_type="collab/owner/repo/AnkiOpsQA",
                    fields={"Question": "CQ", "Answer": "CA"},
                ),
            ]
        },
        collection_root=tmp_path,
        overwrite=True,
    )

    assert "<!-- note_type: AnkiOpsQA -->" in (tmp_path / "LocalDeck.md").read_text(
        encoding="utf-8"
    )
    collab_content = (collab_root / "CollabDeck.md").read_text(encoding="utf-8")
    assert "<!-- note_type: collab/owner/repo/AnkiOpsQA -->" in collab_content
    assert "Q: CQ" in collab_content


def test_deserialize_skips_existing_targets_without_overwrite(
    tmp_path: Any, fs: Any
) -> None:
    _init_collection(tmp_path, fs)
    target = tmp_path / "Existing.md"
    target.write_text("keep me", encoding="utf-8")

    deserialize(
        {"decks": [_serialized_deck(name="Existing", note_key="nk-existing")]},
        collection_root=tmp_path,
        overwrite=False,
    )

    assert target.read_text(encoding="utf-8") == "keep me"


def test_deserialize_from_file_uses_source_schema(
    tmp_path: Any, fs: Any, monkeypatch: Any
) -> None:
    _set_collection_paths(monkeypatch, tmp_path)
    _init_collection(tmp_path, fs)
    json_file = tmp_path / "in.json"
    json_file.write_text(
        """
{
  "collection": {"serialized_at": "2026-06-05T00:00:00Z"},
  "decks": [
    {
      "source": "local",
      "name": "FromFile",
      "notes": [
        {
          "note_key": "nk-file",
          "note_type": "AnkiOpsQA",
          "fields": {"Question": "Q file", "Answer": "A file"},
          "tags": []
        }
      ]
    }
  ]
}
""".strip(),
        encoding="utf-8",
    )

    deserialize_from_file(json_file, overwrite=True)

    content = (tmp_path / "FromFile.md").read_text(encoding="utf-8")
    assert "<!-- note_key: nk-file -->" in content
    assert "<!-- note_type: AnkiOpsQA -->" in content
