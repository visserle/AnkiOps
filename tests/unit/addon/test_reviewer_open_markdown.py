from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest


def _load_module(monkeypatch: Any) -> Any:
    aqt = ModuleType("aqt")
    aqt.gui_hooks = SimpleNamespace(
        reviewer_did_show_question=[], browser_menus_did_init=[]
    )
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

    class _Url:
        def __init__(self: Any, value: str) -> None:
            self.value = value

        def toString(self: Any) -> str:
            return self.value

    class _Qt:
        class ShortcutContext:
            WidgetWithChildrenShortcut = object()

    qt.QDesktopServices = SimpleNamespace(openUrl=lambda _url: True)
    qt.QKeySequence = _KeySequence
    qt.QShortcut = _Shortcut
    qt.QUrl = _Url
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
    module_path = Path(__file__).parents[3] / "anki_addon" / "reviewer_open_markdown.py"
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
        "Q: Example\n\n```markdown\n<!-- note_key: note-abc -->\n````\n",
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


def test_git_repository_root_returns_nearest_repository(
    monkeypatch: Any, tmp_path: Path
) -> None:
    module = _load_module(monkeypatch)
    outer_root = tmp_path / "outer"
    (outer_root / ".git").mkdir(parents=True)
    inner_root = outer_root / "collab" / "owner" / "repo"
    inner_root.mkdir(parents=True)
    (inner_root / ".git").write_text("gitdir: ../.git/modules/repo\n")
    note = inner_root / "deck" / "Notes.md"

    assert module._git_repository_root(note) == inner_root


def test_git_repository_root_returns_none_outside_repository(
    monkeypatch: Any, tmp_path: Path
) -> None:
    module = _load_module(monkeypatch)

    assert module._git_repository_root(tmp_path / "Deck.md") is None


def test_vscode_folder_url_encodes_repository_path(
    monkeypatch: Any, tmp_path: Path
) -> None:
    module = _load_module(monkeypatch)
    repository = tmp_path / "Repo with spaces"

    assert module._vscode_folder_url(repository).toString() == (
        f"vscode://file/{repository.as_posix().replace(' ', '%20')}/"
    )


def test_vscode_url_encodes_path_and_line(monkeypatch: Any, tmp_path: Path) -> None:
    module = _load_module(monkeypatch)
    location = module.MarkdownLocation(tmp_path / "Deck with spaces.md", 12)

    assert module._vscode_url(location).toString() == (
        f"vscode://file/{location.path.as_posix().replace(' ', '%20')}:12:1"
    )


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


def test_browser_shortcut_opens_selected_note_and_is_installed_once(
    monkeypatch: Any, tmp_path: Path
) -> None:
    module = _load_module(monkeypatch)
    (tmp_path / ".git").mkdir()
    deck_file = tmp_path / "Deck.md"
    deck_file.write_text("<!-- note_key: note-abc -->\nQ: Open me\n", encoding="utf-8")
    opened_urls: list[str] = []
    monkeypatch.setattr(
        module.QDesktopServices,
        "openUrl",
        lambda url: opened_urls.append(url.toString()) or True,
    )
    note = {"AnkiOps Key": "note-abc"}
    browser = SimpleNamespace(
        selected_notes=lambda: [42],
        table=SimpleNamespace(get_current_note=lambda: None),
    )
    mw = SimpleNamespace(col=SimpleNamespace(get_note=lambda _note_id: note))

    module.add_browser_open_markdown_shortcut(mw, lambda: tmp_path)
    hook = module.gui_hooks.browser_menus_did_init[0]
    hook(browser)
    shortcut = browser._ankiops_browser_open_markdown_shortcut
    hook(browser)
    shortcut.activated.callback()

    assert shortcut.parent is browser
    assert shortcut.context is module.Qt.ShortcutContext.WidgetWithChildrenShortcut
    assert shortcut.whats_this == "Open this AnkiOps note in VS Code"
    assert opened_urls == [
        f"vscode://file/{tmp_path.as_posix()}/",
        f"vscode://file/{deck_file.as_posix()}:1:1",
    ]


def test_browser_shortcut_requires_a_single_selected_note(
    monkeypatch: Any,
) -> None:
    module = _load_module(monkeypatch)
    messages: list[str] = []
    monkeypatch.setattr(module, "tooltip", messages.append)
    browser = SimpleNamespace(selected_notes=lambda: [1, 2])
    mw = SimpleNamespace(col=SimpleNamespace())

    module.open_browser_selected_note(mw, browser, lambda: None)

    assert messages == ["Select a single note in the Browser to open it in VS Code."]


def test_open_reviewed_card_reports_vscode_handler_failure(
    monkeypatch: Any, tmp_path: Path
) -> None:
    module = _load_module(monkeypatch)
    (tmp_path / ".git").mkdir()
    (tmp_path / "Deck.md").write_text(
        "<!-- note_key: note-abc -->\nQ: Open me\n", encoding="utf-8"
    )
    messages: list[str] = []
    monkeypatch.setattr(module, "tooltip", messages.append)
    monkeypatch.setattr(module.QDesktopServices, "openUrl", lambda _url: False)
    card = SimpleNamespace(note=lambda: {"AnkiOps Key": "note-abc"})
    mw = SimpleNamespace(reviewer=SimpleNamespace(card=card))

    module.open_reviewed_card(mw, lambda: tmp_path)

    assert messages == [
        "Could not open VS Code. Make sure the `vscode://` URL handler is registered."
    ]


def test_open_reviewed_card_reports_note_without_git_repository(
    monkeypatch: Any, tmp_path: Path
) -> None:
    module = _load_module(monkeypatch)
    (tmp_path / "Deck.md").write_text(
        "<!-- note_key: note-abc -->\nQ: Open me\n", encoding="utf-8"
    )
    messages: list[str] = []
    opened_urls: list[Any] = []
    monkeypatch.setattr(module, "tooltip", messages.append)
    monkeypatch.setattr(
        module.QDesktopServices,
        "openUrl",
        lambda url: opened_urls.append(url) or True,
    )
    card = SimpleNamespace(note=lambda: {"AnkiOps Key": "note-abc"})
    mw = SimpleNamespace(reviewer=SimpleNamespace(card=card))

    module.open_reviewed_card(mw, lambda: tmp_path)

    assert messages == ["Could not find this note's Git repository."]
    assert opened_urls == []


def test_open_reviewed_collab_card_opens_repo_and_note_uri(
    monkeypatch: Any, tmp_path: Path
) -> None:
    module = _load_module(monkeypatch)
    (tmp_path / ".git").mkdir()
    collab_root = tmp_path / "collab" / "owner" / "repo"
    (collab_root / ".git").mkdir(parents=True)
    deck_file = collab_root / "Deck.md"
    deck_file.write_text("<!-- note_key: note-abc -->\nQ: Open me\n", encoding="utf-8")
    opened_urls: list[str] = []
    monkeypatch.setattr(
        module.QDesktopServices,
        "openUrl",
        lambda url: opened_urls.append(url.toString()) or True,
    )
    note = {"AnkiOps Key": "note-abc"}
    card = SimpleNamespace(nid=42, note=lambda: note)
    mw = SimpleNamespace(reviewer=SimpleNamespace(card=card))

    module.open_reviewed_card(mw, lambda: tmp_path)

    assert opened_urls == [
        f"vscode://file/{collab_root.as_posix()}/",
        f"vscode://file/{deck_file.as_posix()}:1:1",
    ]
