"""Open the currently reviewed AnkiOps note in VS Code."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import quote

from aqt import gui_hooks
from aqt.qt import QDesktopServices, QKeySequence, QShortcut, Qt, QUrl
from aqt.utils import tooltip

from .protocol import ANKIOPS_KEY_FIELD_NAME

_NOTE_KEY_COMMENT = "<!-- note_key: {} -->"
_RESERVED_MARKDOWN_FILES = {
    "CHANGELOG.MD",
    "CODE_OF_CONDUCT.MD",
    "CONTRIBUTING.MD",
    "FUNDING.MD",
    "LICENSE.MD",
    "README.MD",
    "SECURITY.MD",
    "SUPPORT.MD",
}
_SHORTCUT_ATTRIBUTE = "_ankiops_open_markdown_shortcut"


@dataclass(frozen=True)
class MarkdownLocation:
    """The Markdown line to open for a note."""

    path: Path
    line: int


def _ankiops_key_from_card(card: Any) -> str | None:
    try:
        note_key = card.note()[ANKIOPS_KEY_FIELD_NAME]
    except (AttributeError, KeyError, TypeError):
        return None
    if not isinstance(note_key, str) or not note_key.strip():
        return None
    return note_key.strip()


def _markdown_files(collection_root: Path) -> Iterator[Path]:
    """Yield deck files from the local source and subscribed collab sources."""
    collab_root = collection_root / "collab"
    source_roots = [collection_root]
    source_roots.extend(
        path
        for path in collab_root.glob("*/*")
        if path.is_dir() and not path.parent.name.startswith(".")
    )

    for source_root in source_roots:
        try:
            files = sorted(source_root.iterdir(), key=lambda path: path.name)
        except OSError:
            continue
        for path in files:
            if (
                not path.is_file()
                or path.suffix.lower() != ".md"
                or path.name.upper() in _RESERVED_MARKDOWN_FILES
            ):
                continue
            try:
                resolved = path.resolve()
            except OSError:
                continue
            if resolved.is_relative_to(collection_root):
                yield resolved


def _note_key_line(path: Path, note_key: str) -> int | None:
    """Return the line holding a note's key comment, if present."""
    comment = _NOTE_KEY_COMMENT.format(note_key)
    in_code_block = False
    try:
        with path.open(encoding="utf-8") as markdown:
            for line_number, line in enumerate(markdown, start=1):
                stripped = line.lstrip()
                if stripped.startswith(("```", "~~~")):
                    in_code_block = not in_code_block
                    continue
                if not in_code_block and line.strip() == comment:
                    return line_number
    except (OSError, UnicodeError):
        return None
    return None


def find_markdown_location(
    collection_root: Path, note_key: str
) -> MarkdownLocation | None:
    """Find the note's current Markdown location by its AnkiOps Key."""
    matches: list[MarkdownLocation] = []
    for path in _markdown_files(collection_root):
        line = _note_key_line(path, note_key)
        if line is not None:
            matches.append(MarkdownLocation(path, line))
    if len(matches) > 1:
        raise ValueError(
            f"Found multiple Markdown note blocks for AnkiOps Key '{note_key}'."
        )
    return matches[0] if matches else None


def _git_repository_root(path: Path) -> Path | None:
    for parent in path.parents:
        if (parent / ".git").exists():
            return parent
    return None


def _vscode_folder_url(path: Path) -> QUrl:
    encoded_path = quote(path.as_posix(), safe="/:")
    return QUrl(f"vscode://file/{encoded_path}/")


def _vscode_url(location: MarkdownLocation) -> QUrl:
    path = quote(location.path.as_posix(), safe="/:")
    return QUrl(f"vscode://file/{path}:{location.line}:1")


def open_reviewed_card(
    mw: Any, get_collection_dir: Callable[[], Path | None]
) -> None:
    """Open the note's Git repository and Markdown location in VS Code."""
    card = getattr(getattr(mw, "reviewer", None), "card", None)
    if card is None:
        tooltip("There is no current review card to open.")
        return

    note_key = _ankiops_key_from_card(card)
    if note_key is None:
        tooltip("This note does not have an AnkiOps Key to locate in Markdown.")
        return

    try:
        collection_root = get_collection_dir()
    except ValueError as error:
        tooltip(str(error))
        return
    if collection_root is None:
        tooltip(
            "Set collection_dir in Tools → Add-ons → AnkiOps → Config "
            "to open AnkiOps notes in VS Code."
        )
        return
    collection_root = collection_root.resolve()

    try:
        location = find_markdown_location(collection_root, note_key)
    except ValueError as error:
        tooltip(str(error))
        return
    if location is None:
        tooltip(
            "Could not find this note in AnkiOps Markdown. "
            "Make sure it has been synced with ankiops."
        )
        return

    repository_root = _git_repository_root(location.path)
    if repository_root is None:
        tooltip("Could not find this note's Git repository.")
        return

    urls = (_vscode_folder_url(repository_root), _vscode_url(location))
    if not all(QDesktopServices.openUrl(url) for url in urls):
        tooltip(
            "Could not open VS Code. Make sure the `vscode://` URL handler "
            "is registered."
        )


def add_reviewer_open_markdown_shortcut(
    mw: Any, get_collection_dir: Callable[[], Path | None]
) -> None:
    """Register the platform-standard Open shortcut in Anki's reviewer."""
    def on_reviewer_did_show_question(_card: Any) -> None:
        reviewer = getattr(mw, "reviewer", None)
        web = getattr(reviewer, "web", None)
        if web is None or getattr(reviewer, _SHORTCUT_ATTRIBUTE, None) is not None:
            return

        shortcut = QShortcut(QKeySequence(QKeySequence.StandardKey.Open), web)
        shortcut.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        shortcut.setWhatsThis("Open this AnkiOps note in VS Code")
        shortcut.activated.connect(
            lambda: open_reviewed_card(mw, get_collection_dir)
        )
        setattr(reviewer, _SHORTCUT_ATTRIBUTE, shortcut)

    gui_hooks.reviewer_did_show_question.append(on_reviewer_did_show_question)
