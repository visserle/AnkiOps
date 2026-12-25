"""Anki collection actions for AnkiOpsConnect."""

from __future__ import annotations

import logging
from importlib import import_module
from typing import Any, cast

from .note_types import field_names, required_note_type
from .protocol import AnkiOpsConnectActionError

logger = logging.getLogger(__name__)

CARD_SNAPSHOT_COLUMNS = (
    "id",
    "nid",
    "ord",
    "did",
    "queue",
    "type",
    "due",
    "ivl",
    "factor",
    "reps",
    "lapses",
    "left",
    "odue",
    "odid",
)


def get_active_profile_action(col: Any, _params: dict[str, Any]) -> str:
    if hasattr(col, "ankiops_connect_active_profile"):
        return str(col.ankiops_connect_active_profile)
    try:
        aqt: Any = import_module("aqt")
    except Exception:
        return ""
    profile_manager = getattr(getattr(aqt, "mw", None), "pm", None)
    name = getattr(profile_manager, "name", "")
    if callable(name):
        return str(name())
    return str(name)


def deck_names_and_ids_action(col: Any, _params: dict[str, Any]) -> dict[str, int]:
    decks = col.decks
    if hasattr(decks, "all_names_and_ids"):
        return {deck.name: int(deck.id) for deck in decks.all_names_and_ids()}
    if hasattr(decks, "decks"):
        return {deck["name"]: int(deck_id) for deck_id, deck in decks.decks.items()}
    raise AnkiOpsConnectActionError("Cannot read Anki deck names.")


def find_notes_action(col: Any, params: dict[str, Any]) -> list[int]:
    return [int(note_id) for note_id in col.find_notes(params.get("query") or "")]


def find_cards_action(col: Any, params: dict[str, Any]) -> list[int]:
    return [int(card_id) for card_id in col.find_cards(params.get("query") or "")]


def notes_info_action(col: Any, params: dict[str, Any]) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for note_id in params.get("notes") or []:
        note = _get_note_or_none(col, int(note_id))
        if note is None:
            continue
        model = note.note_type() or {}
        fields = {
            name: {"value": value, "order": index}
            for index, (name, value) in enumerate(
                note_field_values(note, model).items()
            )
        }
        results.append(
            {
                "noteId": int(note_id),
                "modelName": model.get("name", ""),
                "fields": fields,
                "cards": _note_card_ids(col, int(note_id)),
                "tags": list(getattr(note, "tags", [])),
            }
        )
    return results


def cards_info_action(col: Any, params: dict[str, Any]) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    deck_names: dict[int, str] = {}
    note_types: dict[int, str] = {}
    for card_id in params.get("cards") or []:
        card = _get_card_or_none(col, int(card_id))
        if card is None:
            continue
        note_id = _card_note_id(card)
        deck_id = _card_deck_id(card)
        if note_id not in note_types:
            note_types[note_id] = note_type_name(_get_note_or_none(col, note_id))
        if deck_id not in deck_names:
            deck_names[deck_id] = _deck_name(col, deck_id)
        results.append(
            {
                "cardId": int(card_id),
                "note": note_id,
                "deckName": deck_names[deck_id],
                "modelName": note_types[note_id],
                "ord": _card_ordinal(card),
                "flags": _flag(card),
            }
        )
    return results


def create_deck_action(col: Any, params: dict[str, Any]) -> int:
    return _deck_id(col, params.get("deck") or "", create=True)


def delete_decks_action(col: Any, params: dict[str, Any]) -> None:
    cards_too = params.get("cardsToo")
    if not isinstance(cards_too, bool) or not cards_too:
        raise AnkiOpsConnectActionError("deleteDecks requires cardsToo=true.")
    deck_ids = [
        deck_id
        for deck_name in params.get("decks") or []
        if (deck_id := _existing_deck_id(col, str(deck_name))) is not None
    ]
    if not deck_ids:
        return None
    decks = col.decks
    if hasattr(decks, "remove"):
        decks.remove(deck_ids)
        return None
    if hasattr(decks, "rem"):
        for deck_id in deck_ids:
            decks.rem(deck_id, cardsToo=True)
        return None
    raise AnkiOpsConnectActionError("Cannot delete Anki decks.")


def set_card_flags_action(col: Any, params: dict[str, Any]) -> dict[str, int]:
    """Set flags by note ID + card ordinal after note/card generation changes."""
    raw_updates = params.get("updates") or []
    updates: dict[tuple[int, int], int] = {}
    for update in raw_updates:
        if not isinstance(update, dict):
            raise AnkiOpsConnectActionError("Each card flag update must be an object.")
        note_id = update.get("noteId")
        ordinal = update.get("ord")
        flag = update.get("flag")
        if (
            isinstance(note_id, bool)
            or not isinstance(note_id, int)
            or note_id <= 0
            or isinstance(ordinal, bool)
            or not isinstance(ordinal, int)
            or ordinal < 0
            or isinstance(flag, bool)
            or not isinstance(flag, int)
            or not 0 <= flag <= 7
        ):
            raise AnkiOpsConnectActionError(
                "Card flag updates require positive noteId, non-negative ord, "
                "and flag from 0 to 7."
            )
        key = (note_id, ordinal)
        if key in updates:
            raise AnkiOpsConnectActionError(
                f"Duplicate card flag update for note {note_id}, ordinal {ordinal}."
            )
        updates[key] = flag

    if not updates:
        return {"updated": 0, "missing": 0}

    note_ids = sorted({note_id for note_id, _ordinal in updates})
    card_ids_by_note_ordinal: dict[tuple[int, int], int] = {}
    for start in range(0, len(note_ids), 500):
        note_id_batch = note_ids[start : start + 500]
        placeholders = ",".join("?" for _ in note_id_batch)
        rows = col.db.all(
            f"select id, nid, ord from cards where nid in ({placeholders})",
            *note_id_batch,
        )
        card_ids_by_note_ordinal.update(
            {
                (int(note_id), int(ordinal)): int(card_id)
                for card_id, note_id, ordinal in rows
            }
        )
    card_ids_by_flag: dict[int, list[int]] = {}
    missing = 0
    for key, flag in updates.items():
        card_id = card_ids_by_note_ordinal.get(key)
        if card_id is None:
            # Cards whose template/cloze requirement is not currently met do
            # not exist yet; a later sync will apply the flag if generated.
            missing += 1
            continue
        card_ids_by_flag.setdefault(flag, []).append(card_id)

    setter = getattr(col, "set_user_flag_for_cards", None)
    if not callable(setter):
        raise AnkiOpsConnectActionError(
            "This Anki version does not expose the safe card-flag operation."
        )
    for flag, card_ids in sorted(card_ids_by_flag.items()):
        setter(flag, card_ids)

    return {
        "updated": sum(len(card_ids) for card_ids in card_ids_by_flag.values()),
        "missing": missing,
    }


def change_deck_action(col: Any, params: dict[str, Any]) -> None:
    card_ids = [int(card_id) for card_id in params.get("cards") or []]
    deck_id = _deck_id(col, params.get("deck") or "", create=True)
    sched = getattr(col, "sched", None)
    if sched is not None and hasattr(sched, "set_deck"):
        sched.set_deck(card_ids, deck_id)
        return None
    for card_id in card_ids:
        card = _get_card_or_none(col, card_id)
        if card is None:
            continue
        setattr(card, "did", deck_id)
        _save_card(col, card)
    return None


def update_note_action(col: Any, params: dict[str, Any]) -> None:
    payload = params.get("note") or {}
    # pi-lens-ignore: unchecked-throwing-call-python
    note = _get_note_or_none(col, int(payload.get("id") or 0))
    if note is None:
        raise AnkiOpsConnectActionError(f"Note not found: {payload.get('id')}")
    for field_name, value in (payload.get("fields") or {}).items():
        set_note_field(note, field_name, value)
    if "tags" in payload:
        note.tags = list(payload["tags"])
    _save_note(col, note)
    return None


def delete_notes_action(col: Any, params: dict[str, Any]) -> None:
    # pi-lens-ignore: unchecked-throwing-call-python
    note_ids = [int(note_id) for note_id in params.get("notes") or []]
    if hasattr(col, "remove_notes"):
        col.remove_notes(note_ids)
        return None
    raise AnkiOpsConnectActionError("Cannot delete Anki notes.")


def can_add_notes_with_error_detail_action(
    col: Any, params: dict[str, Any]
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for note_payload in params.get("notes") or []:
        try:
            _validate_note_payload_for_add(col, note_payload)
        except Exception as error:
            results.append({"canAdd": False, "error": str(error)})
        else:
            results.append({"canAdd": True})
    return results


def add_notes_action(col: Any, params: dict[str, Any]) -> list[int | str]:
    results: list[int | str] = []
    for note_payload in params.get("notes") or []:
        try:
            results.append(_add_note(col, note_payload))
        except Exception as error:
            results.append(str(error))
    return results


def get_media_dir_path_action(col: Any, _params: dict[str, Any]) -> str:
    media = getattr(col, "media", None)
    directory = getattr(media, "dir", None)
    if callable(directory):
        return str(directory())
    if directory:
        return str(directory)
    raise AnkiOpsConnectActionError("Cannot read Anki media directory.")


def load_notes(col: Any, note_ids: list[int]) -> dict[int, Any]:
    notes: dict[int, Any] = {}
    for note_id in note_ids:
        try:
            note = col.get_note(note_id)
        except Exception as error:
            raise AnkiOpsConnectActionError(f"Note not found: {note_id}") from error
        if note is None:
            raise AnkiOpsConnectActionError(f"Note not found: {note_id}")
        notes[note_id] = note
    return notes


def note_type_name(note: Any) -> str:
    if note is None:
        return ""
    notetype = note.note_type()
    if notetype:
        return cast(str, notetype.get("name", ""))
    return ""


def note_field_values(note: Any, model: Any) -> dict[str, str]:
    names = field_names(model)
    raw_fields = getattr(note, "fields", None)
    if isinstance(raw_fields, dict):
        return {name: raw_fields.get(name, "") for name in names}
    if raw_fields is not None:
        return {
            name: raw_fields[index] if index < len(raw_fields) else ""
            for index, name in enumerate(names)
        }
    return {}


def card_snapshot(col: Any, note_ids: list[int]) -> dict[int, tuple[Any, ...]]:
    if hasattr(col, "ankiops_connect_cards_snapshot"):
        return cast(
            dict[int, tuple[Any, ...]],
            col.ankiops_connect_cards_snapshot(note_ids),
        )

    placeholders = ",".join("?" for _ in note_ids)
    columns = ", ".join(CARD_SNAPSHOT_COLUMNS)
    rows = col.db.all(
        f"select {columns} from cards where nid in ({placeholders})",
        *note_ids,
    )
    snapshot: dict[int, tuple[Any, ...]] = {}
    for row in rows:
        values = tuple(row)
        # pi-lens-ignore: unchecked-throwing-call-python
        snapshot[int(values[0])] = values
    return snapshot


def _get_note_or_none(col: Any, note_id: int) -> Any | None:
    try:
        return col.get_note(note_id)
    except Exception:
        return None


def _get_card_or_none(col: Any, card_id: int) -> Any | None:
    try:
        return col.get_card(card_id)
    except Exception:
        return None


def _note_card_ids(col: Any, note_id: int) -> list[int]:
    try:
        return [int(card_id) for card_id in col.find_cards(f"nid:{note_id}")]
    except Exception:
        return []


def _card_note_id(card: Any) -> int:
    # pi-lens-ignore: unchecked-throwing-call-python
    return int(getattr(card, "nid", getattr(card, "note", 0)))


def _card_deck_id(card: Any) -> int:
    # pi-lens-ignore: unchecked-throwing-call-python
    return int(getattr(card, "did", getattr(card, "deck_id", 0)))


def _card_ordinal(card: Any) -> int:
    # pi-lens-ignore: unchecked-throwing-call-python
    return int(getattr(card, "ord", 0))


def _flag(card: Any) -> int:
    # Only the low three bits are the user-visible Anki flag color.
    # pi-lens-ignore: unchecked-throwing-call-python
    return int(getattr(card, "flags", 0)) & 0b111


def _deck_name(col: Any, deck_id: int) -> str:
    decks = col.decks
    if hasattr(decks, "name"):
        return decks.name(deck_id) or ""
    if hasattr(decks, "name_if_exists"):
        return decks.name_if_exists(deck_id) or ""
    return ""


def _existing_deck_id(col: Any, deck_name: str) -> int | None:
    decks = col.decks
    if hasattr(decks, "all_names_and_ids"):
        for deck in decks.all_names_and_ids():
            if deck.name == deck_name:
                # pi-lens-ignore: unchecked-throwing-call-python
                return int(deck.id)
    if hasattr(decks, "by_name"):
        deck = decks.by_name(deck_name)
        if deck:
            # pi-lens-ignore: unchecked-throwing-call-python
            return int(deck["id"])
    return None


def _deck_id(col: Any, deck_name: str, *, create: bool) -> int:
    if not deck_name:
        raise AnkiOpsConnectActionError("deck is required.")
    deck_id = _existing_deck_id(col, deck_name)
    if deck_id is not None:
        return deck_id
    if not create:
        raise AnkiOpsConnectActionError(f"deck was not found: {deck_name}")
    decks = col.decks
    if hasattr(decks, "id"):
        # pi-lens-ignore: unchecked-throwing-call-python
        return int(decks.id(deck_name))
    raise AnkiOpsConnectActionError(f"Cannot create deck: {deck_name}")


def _save_card(col: Any, card: Any) -> None:
    if hasattr(col, "update_card"):
        col.update_card(card)
    elif hasattr(card, "flush"):
        card.flush()


def _validate_note_payload_for_add(col: Any, note_payload: dict[str, Any]) -> None:
    required_note_type(col, note_payload.get("modelName") or "")
    _deck_id(col, note_payload.get("deckName") or "", create=False)


def _new_note(col: Any, model: Any) -> Any:
    if hasattr(col, "new_note"):
        return col.new_note(model)
    try:
        anki_notes: Any = import_module("anki.notes")
    except Exception as error:
        raise AnkiOpsConnectActionError("Cannot create Anki note.") from error
    return anki_notes.Note(col, model)


def _add_note(col: Any, note_payload: dict[str, Any]) -> int:
    _validate_note_payload_for_add(col, note_payload)
    model = required_note_type(col, note_payload.get("modelName") or "")
    deck_id = _deck_id(col, note_payload.get("deckName") or "", create=False)
    note = _new_note(col, model)
    for field_name, value in (note_payload.get("fields") or {}).items():
        set_note_field(note, field_name, value)
    note.tags = list(note_payload.get("tags") or [])

    if hasattr(col, "add_note"):
        result = col.add_note(note, deck_id)
        if isinstance(result, int):
            return result
        note_id = getattr(note, "id", 0)
        if note_id:
            # pi-lens-ignore: unchecked-throwing-call-python
            return int(note_id)
    raise AnkiOpsConnectActionError("Cannot add Anki note.")


def set_note_field(note: Any, field_name: str, value: str) -> None:
    try:
        note[field_name] = value
        return
    except Exception as error:
        logger.debug("Note mapping assignment failed for %s: %s", field_name, error)

    raw_fields = getattr(note, "fields", None)
    if isinstance(raw_fields, dict):
        raw_fields[field_name] = value
        return
    if raw_fields is not None:
        names = field_names(note.note_type() or {})
        try:
            raw_fields[names.index(field_name)] = value
            return
        except ValueError as error:
            raise AnkiOpsConnectActionError(f"Field not found: {field_name}") from error
    raise AnkiOpsConnectActionError(f"Cannot update field: {field_name}")


def _save_note(col: Any, note: Any) -> None:
    if hasattr(col, "update_note"):
        col.update_note(note)
    elif hasattr(col, "updateNote"):
        col.updateNote(note)
    elif hasattr(note, "flush"):
        note.flush()
