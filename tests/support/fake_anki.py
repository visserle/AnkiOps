"""Stateful fake Anki backend used in tests."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from ankiops.anki_rpc import AnkiConnectionError
from ankiops.notes import normalize_tags


class MockAnki:
    """Stateful mock of Anki's HTTP action dispatcher."""

    def __init__(self: MockAnki) -> None:
        self.decks: dict[str, int] = {"Default": 1}  # Name -> ID
        self.notes: dict[int, dict[str, Any]] = {}  # ID -> Note dict
        self.cards: dict[int, dict[str, Any]] = {}  # ID -> Card dict
        self.next_note_id = 100
        self.next_card_id = 1000
        self.next_deck_id = 10
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.active_profile = "TestProfile"
        self.media_dir: Path | None = None
        self.fail_actions: dict[str, Exception] = {}

    def _base_model_name(self: Any, model_name: str | None) -> str | None:
        if model_name == "RenamedQA":
            return "AnkiOpsQA"
        if model_name and model_name.startswith("collab/"):
            return model_name.split("/")[-1]
        return model_name

    def _search_value(self: Any, term: str) -> str:
        value = term.split(":", 1)[1]
        if len(value) >= 2 and value[0] == '"' and value[-1] == '"':
            return value[1:-1].replace('\\"', '"').replace("\\\\", "\\")
        return value

    def invoke(self: Any, action: str, **params: Any) -> Any:
        self.calls.append((action, params))
        if action in self.fail_actions:
            raise self.fail_actions[action]

        match action:
            case "getActiveProfile":
                return self.active_profile

            case "version":
                return 6

            case "getMediaDirPath":
                if self.media_dir is None:
                    raise AnkiConnectionError("media dir not configured")
                self.media_dir.mkdir(parents=True, exist_ok=True)
                return str(self.media_dir)

            case "deckNamesAndIds":
                return self.decks

            case "findCards":
                query = params.get("query", "")
                found_cards = []
                or_groups = query.split(" OR ")

                for card_id, card in self.cards.items():
                    matches_any_group = False

                    for group in or_groups:
                        terms = group.strip().split()
                        if not terms:
                            continue

                        matches_all_terms = True
                        for term in terms:
                            if term.startswith("note:"):
                                model = self._search_value(term)
                                note = self.notes.get(card["note"])
                                if not note or note["modelName"] != model:
                                    matches_all_terms = False
                                    break
                            elif term.startswith("deck:"):
                                deck_name = self._search_value(term)
                                if card["deckName"] != deck_name:
                                    matches_all_terms = False
                                    break

                        if matches_all_terms:
                            matches_any_group = True
                            break

                    if matches_any_group:
                        found_cards.append(card_id)

                return found_cards

            case "cardsInfo":
                card_ids = params.get("cards", [])
                return [
                    self.cards[card_id] for card_id in card_ids if card_id in self.cards
                ]

            case "notesInfo":
                note_ids = params.get("notes", [])
                return [
                    self.notes[note_id] for note_id in note_ids if note_id in self.notes
                ]

            case "multi":
                actions = params.get("actions", [])
                results = []
                for act in actions:
                    res = self.invoke(act["action"], **act.get("params", {}))
                    results.append(res)
                return results

            case "convertNotesToNoteType":
                return self.convert_notes_to_note_type(
                    params["noteIds"],
                    params["oldNoteType"],
                    params["newNoteType"],
                )

            case "modelNames":
                return [
                    "AnkiOpsQA",
                    "AnkiOpsReversed",
                    "AnkiOpsCloze",
                    "AnkiOpsInput",
                    "AnkiOpsChoice",
                ]

            case "modelFieldNames":
                model = self._base_model_name(params.get("modelName"))
                if model == "AnkiOpsQA":
                    return [
                        "Question",
                        "Answer",
                        "Extra",
                        "More",
                        "AI Notes",
                        "AnkiOps Key",
                    ]
                elif model == "AnkiOpsReversed":
                    return [
                        "Front",
                        "Back",
                        "Divider",
                        "Extra",
                        "More",
                        "AI Notes",
                        "AnkiOps Key",
                    ]
                elif model == "AnkiOpsCloze":
                    return [
                        "Text",
                        "Extra",
                        "More",
                        "AI Notes",
                        "AnkiOps Key",
                    ]
                elif model == "AnkiOpsInput":
                    return [
                        "Question",
                        "Input",
                        "Answer",
                        "Extra",
                        "More",
                        "AI Notes",
                        "AnkiOps Key",
                    ]
                elif model == "AnkiOpsChoice":
                    return [
                        "Question",
                        "Choice 1",
                        "Choice 2",
                        "Choice 3",
                        "Choice 4",
                        "Choice 5",
                        "Answer",
                        "Extra",
                        "More",
                        "AI Notes",
                        "AnkiOps Key",
                    ]
                return []

            case "modelStyling":
                return ""

            case "modelTemplates":
                return {}

            case "modelFieldDescriptions":
                return [
                    ""
                    for _field in self.invoke(
                        "modelFieldNames", modelName=params.get("modelName")
                    )
                ]

            case "modelFieldFonts":
                return {}

            case "createDeck":
                name = params["deck"]
                new_id = self.next_deck_id
                self.next_deck_id += 1
                self.decks[name] = new_id
                return new_id

            case "deleteDecks":
                for deck_name in params["decks"]:
                    if any(
                        card["deckName"] == deck_name for card in self.cards.values()
                    ):
                        raise AnkiConnectionError(
                            f"cannot delete non-empty deck: {deck_name}"
                        )
                    self.decks.pop(deck_name, None)
                return None

            case "addNote":
                note_data = params["note"]
                if "deckName" in note_data:
                    deck_name = note_data["deckName"]
                    if deck_name not in self.decks:
                        raise AnkiConnectionError(f"deck was not found: {deck_name}")

                new_id = self.next_note_id
                self.next_note_id += 1

                self.notes[new_id] = {
                    "noteId": new_id,
                    "modelName": note_data["modelName"],
                    "fields": {
                        field_name: {"value": field_value}
                        for field_name, field_value in note_data["fields"].items()
                    },
                    "cards": [],
                    "tags": list(normalize_tags(note_data.get("tags", ()))),
                }
                self._sync_note_cards(new_id, note_data["deckName"])
                return new_id

            case "addNotes":
                notes = params.get("notes", [])
                results = []
                for note_data in notes:
                    results.append(self.invoke("addNote", note=note_data))
                return results

            case "updateNoteFields":
                note_info = params["note"]
                note_id = note_info["id"]
                if note_id in self.notes:
                    for field_name, field_value in note_info["fields"].items():
                        self.notes[note_id]["fields"][field_name] = {
                            "value": field_value
                        }
                    self._sync_note_cards(note_id)
                return None

            case "updateNote":
                note_info = params["note"]
                note_id = note_info["id"]
                if note_id in self.notes:
                    for field_name, field_value in note_info.get("fields", {}).items():
                        self.notes[note_id]["fields"][field_name] = {
                            "value": field_value
                        }
                    if "tags" in note_info:
                        self.notes[note_id]["tags"] = list(
                            normalize_tags(note_info["tags"])
                        )
                    self._sync_note_cards(note_id)
                return None

            case "updateNoteTags":
                note_id = params["note"]
                if note_id in self.notes:
                    self.notes[note_id]["tags"] = list(
                        normalize_tags(params.get("tags", ()))
                    )
                return None

            case "getNoteTags":
                note_id = params["note"]
                note = self.notes.get(note_id)
                return list(note.get("tags", [])) if note else []

            case "deleteNotes":
                note_ids = params["notes"]
                for note_id in note_ids:
                    if note_id in self.notes:
                        card_ids = self.notes[note_id]["cards"]
                        for card_id in card_ids:
                            if card_id in self.cards:
                                del self.cards[card_id]
                        del self.notes[note_id]
                return None

            case "changeDeck":
                cards = params["cards"]
                deck = params["deck"]
                for card_id in cards:
                    if card_id in self.cards:
                        self.cards[card_id]["deckName"] = deck
                return None

            case "setCardFlags":
                updated = 0
                missing = 0
                for update in params.get("updates", []):
                    card = next(
                        (
                            card
                            for card in self.cards.values()
                            if card["note"] == update["noteId"]
                            and card["ord"] == update["ord"]
                        ),
                        None,
                    )
                    if card is None:
                        missing += 1
                    else:
                        card["flags"] = (card["flags"] & ~0b111) | update["flag"]
                        updated += 1
                return {"updated": updated, "missing": missing}

            case "findNotes":
                query = params.get("query", "")

                if "AnkiOps Key:" in query:
                    note_key = query.split(":")[1].strip('"')
                    found = []
                    for note_id, note in self.notes.items():
                        if (
                            note["fields"].get("AnkiOps Key", {}).get("value")
                            == note_key
                        ):
                            found.append(note_id)
                    return found

                or_groups = query.split(" OR ")
                found_notes = []
                for note_id, note in self.notes.items():
                    for group in or_groups:
                        terms = group.strip().split()
                        match_all = True
                        for term in terms:
                            if term.startswith("note:"):
                                model = self._search_value(term)
                                if note["modelName"] != model:
                                    match_all = False
                                    break
                            elif term.startswith("deck:"):
                                deck_match = False
                                target_deck = self._search_value(term)
                                for card in self.cards.values():
                                    if (
                                        card["note"] == note_id
                                        and card["deckName"] == target_deck
                                    ):
                                        deck_match = True
                                        break
                                if not deck_match:
                                    match_all = False
                                    break
                        if match_all:
                            found_notes.append(note_id)
                            break
                return found_notes

            case _:
                return None

    def _expected_card_ordinals(self: Any, note: dict[str, Any]) -> list[int]:
        model_name = self._base_model_name(note["modelName"])
        if model_name == "AnkiOpsCloze":
            text = note["fields"].get("Text", {}).get("value", "")
            numbers = {
                int(number) - 1
                for match in re.finditer(r"\{\{c([1-9]\d*(?:,[1-9]\d*)*)::", text)
                for number in match.group(1).split(",")
            }
            return sorted(numbers)
        if model_name == "AnkiOpsReversed":
            return [0, 1]
        return [0]

    def _sync_note_cards(self: Any, note_id: int, deck_name: str | None = None) -> None:
        note = self.notes[note_id]
        existing_cards: dict[int, dict[str, Any]] = {}
        for card_id in note["cards"]:
            card = self.cards.get(card_id)
            if card is None:
                continue
            card.setdefault("ord", 0)
            card.setdefault("flags", 0)
            existing_cards[card["ord"]] = card
        new_card_deck_name = deck_name or next(
            (card["deckName"] for card in existing_cards.values()), "Default"
        )

        desired_ordinals = self._expected_card_ordinals(note)
        for ordinal, card in list(existing_cards.items()):
            if ordinal not in desired_ordinals:
                del self.cards[card["cardId"]]
                del existing_cards[ordinal]

        card_ids: list[int] = []
        for ordinal in desired_ordinals:
            card = existing_cards.get(ordinal)
            if card is None:
                card_id = self.next_card_id
                self.next_card_id += 1
                card = {
                    "cardId": card_id,
                    "note": note_id,
                    "ord": ordinal,
                    "flags": 0,
                    "deckName": new_card_deck_name,
                    "modelName": note["modelName"],
                }
                self.cards[card_id] = card
            else:
                if deck_name is not None:
                    card["deckName"] = deck_name
                card["modelName"] = note["modelName"]
            card_ids.append(card["cardId"])
        note["cards"] = card_ids

    def add_note(
        self: Any,
        deck_name: str,
        note_type: str,
        fields: dict[str, str],
        tags: Any = (),
    ) -> None:
        """Convenience helper for test setup."""
        if deck_name not in self.decks:
            self.invoke("createDeck", deck=deck_name)

        self.invoke(
            "addNote",
            note={
                "deckName": deck_name,
                "modelName": note_type,
                "fields": fields,
                "tags": list(normalize_tags(tags)),
            },
        )

    def convert_notes_to_note_type(
        self: Any,
        note_ids: list[int],
        old_note_type: str,
        new_note_type: str,
    ) -> None:
        self.calls.append(
            (
                "convertNotesToNoteType",
                {
                    "noteIds": note_ids,
                    "oldNoteType": old_note_type,
                    "newNoteType": new_note_type,
                },
            )
        )
        for note_id in note_ids:
            note = self.notes[note_id]
            if note["modelName"] != old_note_type:
                raise ValueError(
                    f"note {note_id} has model {note['modelName']}, expected "
                    f"{old_note_type}"
                )
            old_fields = set(self.invoke("modelFieldNames", modelName=old_note_type))
            new_fields = set(self.invoke("modelFieldNames", modelName=new_note_type))
            if old_fields != new_fields:
                raise ValueError(
                    f"Cannot convert {old_note_type} to {new_note_type}: "
                    "field names differ"
                )
            note["modelName"] = new_note_type
            for card_id in note["cards"]:
                self.cards[card_id]["modelName"] = new_note_type
