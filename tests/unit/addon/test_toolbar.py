from __future__ import annotations

import importlib.util
import sqlite3
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest


def _load_toolbar_module(monkeypatch: Any) -> Any:
    aqt = ModuleType("aqt")
    qt: Any = ModuleType("aqt.qt")
    utils: Any = ModuleType("aqt.utils")

    class _DummyDialog:
        def __init__(self: Any, *args: Any, **kwargs: Any) -> None:
            pass

        def setWindowTitle(self: Any, title: Any) -> Any:
            pass

        def resize(self: Any, width: Any, height: Any) -> Any:
            pass

        def exec(self: Any) -> Any:
            pass

    class _DummyButtonBox:
        class StandardButton:
            Ok = object()

        def __init__(self: Any, *args: Any, **kwargs: Any) -> None:
            self.accepted = self

        def connect(self: Any, callback: Any) -> Any:
            pass

    class _DummyFontDatabase:
        class SystemFont:
            FixedFont = object()

        @staticmethod
        def systemFont(font: Any) -> Any:
            return object()

    class _DummyPlainTextEdit:
        class LineWrapMode:
            NoWrap = object()

        def __init__(self: Any, *args: Any, **kwargs: Any) -> None:
            pass

        def setReadOnly(self: Any, value: Any) -> Any:
            pass

        def setPlainText(self: Any, value: Any) -> Any:
            pass

        def setFont(self: Any, value: Any) -> Any:
            pass

        def setLineWrapMode(self: Any, value: Any) -> Any:
            pass

    class _DummyLayout:
        def __init__(self: Any, *args: Any, **kwargs: Any) -> None:
            pass

        def addWidget(self: Any, widget: Any) -> Any:
            pass

    qt.QDialog = _DummyDialog
    qt.QDialogButtonBox = _DummyButtonBox
    qt.QFontDatabase = _DummyFontDatabase
    qt.QPlainTextEdit = _DummyPlainTextEdit
    qt.QVBoxLayout = _DummyLayout
    utils.showCritical = lambda *args, **kwargs: None
    utils.tooltip = lambda *args, **kwargs: None

    monkeypatch.setitem(sys.modules, "aqt", aqt)
    monkeypatch.setitem(sys.modules, "aqt.qt", qt)
    monkeypatch.setitem(sys.modules, "aqt.utils", utils)
    module_path = Path(__file__).parents[3] / "anki_addon" / "toolbar.py"
    spec = importlib.util.spec_from_file_location(
        "anki_addon_toolbar_test", module_path
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _FakeToolbar:
    def __init__(self: Any) -> None:
        self.handlers: dict[str, Any] = {}

    def create_link(
        self: Any, *, cmd: Any, label: Any, func: Any, tip: Any = None, id: Any = None
    ) -> Any:
        self.handlers[cmd] = func
        title_attr = f'title="{tip}"' if tip else ""
        id_attr = f'id="{id}"' if id else ""
        return (
            f'<a class=hitem tabindex="-1" aria-label="{label}" '
            f"{title_attr} {id_attr} href=# onclick=\"return pycmd('{cmd}')\">"
            f"{label}</a>"
        )


class _FakeRunner:
    def __init__(self: Any) -> None:
        self.commands: list[str] = []

    def run(self: Any, command: str) -> None:
        self.commands.append(command)


def _write_collection_profile(collection_dir: Path, profile_name: str) -> None:
    collection_dir.mkdir(parents=True)
    connection = sqlite3.connect(collection_dir / ".ankiops.db")
    try:
        connection.execute(
            "CREATE TABLE app_state (id INTEGER PRIMARY KEY, profile_name TEXT)"
        )
        connection.execute(
            "INSERT INTO app_state (id, profile_name) VALUES (1, ?)",
            (profile_name,),
        )
        connection.commit()
    finally:
        connection.close()


def _command_runner(
    toolbar_module: Any,
    *,
    config: dict[str, Any],
    profile_name: str,
) -> Any:
    mw = SimpleNamespace(
        addonManager=SimpleNamespace(getConfig=lambda _module_name: config),
        pm=SimpleNamespace(name=profile_name),
    )
    return toolbar_module.AnkiOpsCommandRunner(
        mw=mw,
        addon_module_name="anki_addon",
    )


def test_collection_dir_accepts_single_path_string(
    monkeypatch: Any,
    tmp_path: Any,
) -> None:
    toolbar_module = _load_toolbar_module(monkeypatch)
    collection_dir = tmp_path / "my collection"
    _write_collection_profile(collection_dir, "Default")
    runner = _command_runner(
        toolbar_module,
        config={"collection_dir": str(collection_dir)},
        profile_name="Default",
    )

    assert runner._collection_dir() == collection_dir.resolve()


def test_collection_dir_selects_matching_profile_from_path_list(
    monkeypatch: Any,
    tmp_path: Any,
) -> None:
    toolbar_module = _load_toolbar_module(monkeypatch)
    default_dir = tmp_path / "default-root"
    work_dir = tmp_path / "work-root"
    _write_collection_profile(default_dir, "Default")
    _write_collection_profile(work_dir, "Work")
    runner = _command_runner(
        toolbar_module,
        config={"collection_dir": [str(default_dir), str(work_dir)]},
        profile_name="Work",
    )

    assert runner._collection_dir() == work_dir.resolve()


def test_collection_dir_rejects_no_profile_match(
    monkeypatch: Any,
    tmp_path: Any,
) -> None:
    toolbar_module = _load_toolbar_module(monkeypatch)
    collection_dir = tmp_path / "collection"
    _write_collection_profile(collection_dir, "Default")
    runner = _command_runner(
        toolbar_module,
        config={"collection_dir": [str(collection_dir)]},
        profile_name="Work",
    )

    with pytest.raises(ValueError, match="No configured AnkiOps collection"):
        runner._collection_dir()


def test_collection_dir_uses_first_matching_profile_in_list(
    monkeypatch: Any,
    tmp_path: Any,
) -> None:
    toolbar_module = _load_toolbar_module(monkeypatch)
    first_dir = tmp_path / "first"
    second_dir = tmp_path / "second"
    _write_collection_profile(first_dir, "Work")
    _write_collection_profile(second_dir, "Work")
    runner = _command_runner(
        toolbar_module,
        config={
            "collection_dir": [
                str(first_dir),
                str(second_dir),
                "relative path not reached after a match",
            ]
        },
        profile_name="Work",
    )

    assert runner._collection_dir() == first_dir.resolve()


def test_collection_dir_returns_none_when_unconfigured(monkeypatch: Any) -> None:
    toolbar_module = _load_toolbar_module(monkeypatch)
    runner = _command_runner(
        toolbar_module,
        config={"collection_dir": ""},
        profile_name="Default",
    )

    assert runner._collection_dir() is None


def test_add_toolbar_links_groups_af_and_fa_with_readable_spacing(
    monkeypatch: Any,
) -> None:
    toolbar_module = _load_toolbar_module(monkeypatch)
    links = ["Decks", "Add", "Browse", "Stats", "Sync", "AMBOSS"]
    toolbar = _FakeToolbar()
    runner = _FakeRunner()

    toolbar_module.add_toolbar_links(links, toolbar, runner)

    compact_link = next(link for link in links if "ankiops-toolbar-pair" in link)
    assert links.count(compact_link) == 1
    assert links[4] == compact_link
    assert links[5:] == ["Sync", "AMBOSS"]
    assert compact_link.count("class=hitem") == 2
    assert ">af</a><span" in compact_link
    assert ">|</span><a " in compact_link
    assert ">fa</a>" in compact_link
    assert "margin-left:0" in compact_link
    assert "padding-right:3px" in compact_link
    assert "color:currentColor;font-weight:400" in compact_link
    assert "opacity:" not in compact_link

    toolbar.handlers["ankiops_anki_to_files"]()
    toolbar.handlers["ankiops_files_to_anki"]()
    assert runner.commands == ["af", "fa"]
