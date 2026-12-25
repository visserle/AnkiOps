"""Mapping between Markdown flag keys and Anki card ordinals."""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

from ankiops.note_types import NoteType
from ankiops.notes import AnkiNote, Note

_CLOZE_NUMBERS_RE = re.compile(r"\{\{c([1-9]\d*(?:,[1-9]\d*)*)::")
_CLOZE_FLAG_KEY_RE = re.compile(r"^(?P<template>.*)::c(?P<number>[1-9]\d*)$")


def card_flag_key(config: NoteType, ordinal: int) -> str:
    """Return the Markdown key for an Anki card ordinal.

    Regular cards use their template name. Cloze cards share one template, so
    their key also includes the one-based cloze ordinal (``Cloze::c1``).
    """
    if isinstance(ordinal, bool) or not isinstance(ordinal, int) or ordinal < 0:
        raise ValueError(f"Invalid card ordinal: {ordinal!r}")

    if config.is_cloze:
        if not config.templates:
            raise ValueError(f"Cloze note type {config.name!r} has no card template")
        return f"{config.templates[0].name}::c{ordinal + 1}"

    if ordinal >= len(config.templates):
        raise ValueError(
            f"Card ordinal {ordinal} does not match a template in "
            f"note type {config.name!r}"
        )
    return config.templates[ordinal].name


def card_ordinal_for_flag_key(config: NoteType, key: str) -> int:
    """Resolve a Markdown flag key to the matching Anki card ordinal."""
    if config.is_cloze:
        if not config.templates:
            raise ValueError(f"Cloze note type {config.name!r} has no card template")
        match = _CLOZE_FLAG_KEY_RE.fullmatch(key)
        if match is None or match.group("template") != config.templates[0].name:
            raise ValueError(
                f"Unknown flag key {key!r} for cloze note type "
                f"{config.name!r}; use "
                f"{config.templates[0].name}::c<number> (for example, "
                f"{config.templates[0].name}::c1)"
            )
        return int(match.group("number")) - 1

    matching_ordinals = [
        ordinal
        for ordinal, template in enumerate(config.templates)
        if template.name == key
    ]
    if len(matching_ordinals) != 1:
        if matching_ordinals:
            raise ValueError(
                f"Template name {key!r} is ambiguous in note type {config.name!r}"
            )
        raise ValueError(
            f"Unknown flag key {key!r} for note type {config.name!r}; "
            "keys must match template names"
        )
    return matching_ordinals[0]


def note_card_flags_by_ordinal(note: Note, config: NoteType) -> dict[int, int] | None:
    """Return managed flags keyed by ordinal, or None if flags are unmanaged."""
    if note.card_flags is None:
        return None

    flags_by_ordinal: dict[int, int] = {}
    for key, flag in note.card_flags.items():
        ordinal = card_ordinal_for_flag_key(config, key)
        if ordinal in flags_by_ordinal:
            raise ValueError(
                f"More than one flag key maps to card ordinal {ordinal} "
                f"for note type {config.name!r}"
            )
        flags_by_ordinal[ordinal] = flag
    return flags_by_ordinal


def flags_by_key_for_ordinals(
    config: NoteType,
    flags_by_ordinal: Mapping[int, int] | None,
) -> dict[str, int] | None:
    """Return flags keyed by Markdown names, or None when unmanaged."""
    if flags_by_ordinal is None:
        return None
    flags_by_key = {
        card_flag_key(config, ordinal): flag
        for ordinal, flag in flags_by_ordinal.items()
    }
    if len(flags_by_key) != len(flags_by_ordinal):
        raise ValueError(f"Flag keys are ambiguous for note type {config.name!r}")
    return dict(sorted(flags_by_key.items()))


def card_ordinals_for_note(note: Note, config: NoteType) -> set[int]:
    """Return card ordinals the note's current fields could generate."""
    if not config.is_cloze:
        return set(range(len(config.templates)))

    ordinals: set[int] = set()
    for value in note.fields.values():
        for match in _CLOZE_NUMBERS_RE.finditer(value):
            for number_text in match.group(1).split(","):
                ordinals.add(int(number_text) - 1)
    return ordinals


def anki_card_flags_by_ordinal(
    note: AnkiNote,
    config: NoteType,
    cards_by_id: Mapping[int, Mapping[str, Any]],
) -> tuple[dict[int, int], dict[str, int]]:
    """Read all card ordinals/flags for a note from a bulk ``cardsInfo`` result."""
    flags_by_ordinal: dict[int, int] = {}
    flags_by_key: dict[str, int] = {}
    for card_id in note.card_ids:
        card = cards_by_id.get(card_id)
        if card is None:
            raise ValueError(f"Anki card {card_id} was missing from cardsInfo")

        ordinal = card.get("ord")
        flag = card.get("flags")
        if isinstance(ordinal, bool) or not isinstance(ordinal, int):
            raise ValueError(f"Anki card {card_id} has no valid template ordinal")
        if isinstance(flag, bool) or not isinstance(flag, int) or flag < 0:
            raise ValueError(f"Anki card {card_id} has no valid flag value")
        if ordinal in flags_by_ordinal:
            raise ValueError(
                f"Anki note {note.note_id} has multiple cards with ordinal {ordinal}"
            )

        key = card_flag_key(config, ordinal)
        if key in flags_by_key:
            raise ValueError(
                f"Flag key {key!r} is ambiguous for note type {config.name!r}"
            )
        flags_by_ordinal[ordinal] = flag & 0b111
        flags_by_key[key] = flags_by_ordinal[ordinal]
    return flags_by_ordinal, dict(sorted(flags_by_key.items()))


def desired_flags_for_ordinals(
    note: Note,
    config: NoteType,
    *,
    current_ordinals: set[int] | None = None,
) -> dict[int, int] | None:
    """Return authoritative flag values for cards to reapply after note edits."""
    configured_flags = note_card_flags_by_ordinal(note, config)
    if configured_flags is None:
        return None

    ordinals = card_ordinals_for_note(note, config) | set(configured_flags)
    if current_ordinals:
        ordinals |= current_ordinals
    return {ordinal: configured_flags.get(ordinal, 0) for ordinal in sorted(ordinals)}
