from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest


def _load_module(monkeypatch: Any) -> Any:
    aqt = ModuleType("aqt")
    aqt.gui_hooks = SimpleNamespace(reviewer_did_show_question=[])
    qt: Any = ModuleType("aqt.qt")
    utils: Any = ModuleType("aqt.utils")

    class _Signal:
        def __init__(self: Any) -> None:
            self.callback: Any = None

        def connect(self: Any, callback: Any) -> None:
            self.callback = callback

    class _KeySequence:
        class StandardKey:
            Open = object()

        def __init__(self: Any, key: Any) -> None:
            self.key = key

    class _Shortcut:
        def __init__(self: Any, key: Any, parent: Any) -> None:
            self.key = key
            self.parent = parent
            self.activated = _Signal()
            self.context: Any = None
            self.whats_this: str | None = None

        def setContext(self: Any, context: Any) -> None:
            self.context = context

        def setWhatsThis(self: Any, text: str) -> None:
            self.whats_this = text

    class _Qt:
        class ShortcutContext:
            WidgetWithChildrenShortcut = object()

    qt.QKeySequence = _KeySequence
    qt.QShortcut = _Shortcut
    qt.Qt = _Qt
    utils.tooltip = lambda _message: None

    package = ModuleType("anki_addon")
    package.__path__ = []
    protocol = ModuleType("anki_addon.protocol")
    protocol.ANKIOPS_KEY_FIELD_NAME = "AnkiOps Key"

    monkeypatch.setitem(sys.modules, "anki_addon", package)
    monkeypatch.setitem(sys.modules, "anki_addon.protocol", protocol)
    monkeypatch.setitem(sys.modules, "aqt", aqt)
    monkeypatch.setitem(sys.modules, "aqt.qt", qt)
    monkeypatch.setitem(sys.modules, "aqt.utils", utils)
    module_path = (
        Path(__file__).parents[3] / "anki_addon" / "reviewer_open_markdown.py"
    )
    spec = importlib.util.spec_from_file_location(
        "anki_addon.reviewer_open_markdown_test", module_path
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    return module


def test_find_markdown_location_returns_note_block_start(
    monkeypatch: Any, tmp_path: Path
) -> None:
    module = _load_module(monkeypatch)
    markdown = (
        "<!-- note_key: another-note -->\n"
        "Q: First note\n"
        "\n---\n\n"
        "<!-- note_key: note-abc -->\n"
        "<!-- note_type: AnkiOpsQA -->\n"
        "Q: Target note\n"
    )
    deck_file = tmp_path / "Deck.md"
    deck_file.write_text(markdown, encoding="utf-8")

    location = module.find_markdown_location(tmp_path, "note-abc")

    assert location == module.MarkdownLocation(path=deck_file, line=6)


def test_note_key_text_in_fenced_code_is_not_a_match(
    monkeypatch: Any, tmp_path: Path
) -> None:
    module = _load_module(monkeypatch)
    (tmp_path / "Deck.md").write_text(
        "Q: Example\n\n```markdown\n"
        "<!-- note_key: note-abc -->\n````\n",
        encoding="utf-8",
    )

    assert module.find_markdown_location(tmp_path, "note-abc") is None


def test_find_markdown_location_searches_collab_sources(
    monkeypatch: Any, tmp_path: Path
) -> None:
    module = _load_module(monkeypatch)
    local_deck = tmp_path / "Local.md"
    local_deck.write_text("<!-- note_key: another-note -->\nQ: Local note\n")
    source_root = tmp_path / "collab" / "owner" / "repo"
    source_root.mkdir(parents=True)
    shared_deck = source_root / "Shared.md"
    shared_deck.write_text("<!-- note_key: note-abc -->\nQ: Shared note\n")

    location = module.find_markdown_location(tmp_path, "note-abc")

    assert location == module.MarkdownLocation(path=shared_deck, line=1)


def test_find_markdown_location_rejects_duplicate_note_keys(
    monkeypatch: Any, tmp_path: Path
) -> None:
    module = _load_module(monkeypatch)
    for name in ("One.md", "Two.md"):
        (tmp_path / name).write_text(
            "<!-- note_key: note-abc -->\nQ: Duplicate\n", encoding="utf-8"
        )

    with pytest.raises(ValueError, match="multiple Markdown note blocks"):
        module.find_markdown_location(tmp_path, "note-abc")


def test_vscode_command_uses_goto_and_reuses_window(
    monkeypatch: Any, tmp_path: Path
) -> None:
    module = _load_module(monkeypatch)
    monkeypatch.setattr(module.shutil, "which", lambda command: "/bin/code")
    location = module.MarkdownLocation(tmp_path / "Deck with spaces.md", 12)

    assert module._vscode_command(location) == [
        "/bin/code",
        "--reuse-window",
        "--goto",
        f"{location.path}:12",
    ]


def test_vscode_cli_finds_app_bundle_when_not_in_path(
    monkeypatch: Any, tmp_path: Path
) -> None:
    module = _load_module(monkeypatch)
    cli_path = (
        tmp_path
        / "Applications"
        / "Visual Studio Code.app"
        / "Contents"
        / "Resources"
        / "app"
        / "bin"
        / "code"
    )
    monkeypatch.setattr(module.shutil, "which", lambda _command: None)
    monkeypatch.setattr(module.sys, "platform", "darwin")
    monkeypatch.setattr(
        module.Path, "home", classmethod(lambda _cls: tmp_path)
    )
    monkeypatch.setattr(module.Path, "is_file", lambda path: path == cli_path)
    monkeypatch.setattr(module.os, "access", lambda path, _mode: path == cli_path)

    assert module._vscode_cli() == str(cli_path)


def test_vscode_command_uses_cli_with_goto(
    monkeypatch: Any, tmp_path: Path
) -> None:
    module = _load_module(monkeypatch)
    code = "/Applications/Visual Studio Code.app/Contents/Resources/app/bin/code"
    monkeypatch.setattr(module, "_vscode_cli", lambda: code)
    location = module.MarkdownLocation(tmp_path / "Deck.md", 3)

    assert module._vscode_command(location) == [
        code,
        "--reuse-window",
        "--goto",
        f"{location.path}:3",
    ]


def test_shortcut_is_scoped_to_reviewer_and_installed_once(
    monkeypatch: Any,
) -> None:
    module = _load_module(monkeypatch)
    reviewer = SimpleNamespace(web=object())
    mw = SimpleNamespace(reviewer=reviewer)

    def get_collection_dir() -> Path:
        return Path("/collection")

    module.add_reviewer_open_markdown_shortcut(mw, get_collection_dir)
    hook = module.gui_hooks.reviewer_did_show_question[0]
    hook(object())
    shortcut = reviewer._ankiops_open_markdown_shortcut
    hook(object())

    assert shortcut.parent is reviewer.web
    assert shortcut.context is module.Qt.ShortcutContext.WidgetWithChildrenShortcut
    assert len(module.gui_hooks.reviewer_did_show_question) == 1
    assert shortcut.whats_this == "Open this AnkiOps note in VS Code"


def test_open_reviewed_card_reads_key_from_note_and_launches_vscode(
    monkeypatch: Any, tmp_path: Path
) -> None:
    module = _load_module(monkeypatch)
    deck_file = tmp_path / "Deck.md"
    deck_file.write_text(
        "<!-- note_key: note-abc -->\nQ: Open me\n", encoding="utf-8"
    )
    launched: list[tuple[list[str], dict[str, Any]]] = []
    monkeypatch.setattr(module.shutil, "which", lambda command: "/bin/code")
    monkeypatch.setattr(
        module.subprocess,
        "Popen",
        lambda command, **kwargs: launched.append((command, kwargs)),
    )
    note = {"AnkiOps Key": "note-abc"}
    card = SimpleNamespace(nid=42, note=lambda: note)
    mw = SimpleNamespace(reviewer=SimpleNamespace(card=card))

    module.open_reviewed_card(mw, lambda: tmp_path)

    assert launched == [
        (
            ["/bin/code", "--reuse-window", "--goto", f"{deck_file}:1"],
            {"cwd": str(tmp_path)},
        )
    ]
