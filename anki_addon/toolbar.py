"""Toolbar command runner for the AnkiOps add-on."""

from __future__ import annotations

import shutil
import sqlite3
import subprocess
from importlib import import_module
from pathlib import Path
from typing import Any, cast

_qt = import_module("aqt.qt")
QDialog: Any = _qt.QDialog
QDialogButtonBox: Any = _qt.QDialogButtonBox
QFontDatabase: Any = _qt.QFontDatabase
QPlainTextEdit: Any = _qt.QPlainTextEdit
QVBoxLayout: Any = _qt.QVBoxLayout
_utils = import_module("aqt.utils")
showCritical: Any = _utils.showCritical
tooltip: Any = _utils.tooltip

_COMPACT_LINK_STYLE = "margin-left:0;margin-right:0;padding-left:3px;padding-right:3px;"
_COMPACT_GROUP_STYLE = (
    "display:inline-flex;"
    "align-items:center;"
    "white-space:nowrap;"
    "margin-left:8px;"
    "margin-right:8px;"
)
_SEPARATOR_STYLE = (
    "margin-left:2px;margin-right:2px;color:currentColor;font-weight:400;"
)
_ANKIOPS_DB_FILENAME = ".ankiops.db"


def _linked_profile_name(collection_dir: Path) -> str | None:
    """Read the profile linked to an AnkiOps collection, without modifying it."""
    db_path = collection_dir / _ANKIOPS_DB_FILENAME
    if not db_path.is_file():
        return None

    connection: sqlite3.Connection | None = None
    try:
        connection = sqlite3.connect(
            f"{db_path.resolve().as_uri()}?mode=ro",
            uri=True,
            timeout=1,
        )
        row = connection.execute(
            "SELECT profile_name FROM app_state WHERE id = 1"
        ).fetchone()
    except (OSError, sqlite3.Error):
        return None
    finally:
        if connection is not None:
            connection.close()

    if row is None or not isinstance(row[0], str) or not row[0]:
        return None
    return row[0]


class AnkiOpsCommandRunner:
    def __init__(self, *, mw: Any, addon_module_name: str) -> None:
        self._mw = mw
        self._addon_module_name = addon_module_name

    def run(self, command: str) -> None:
        binary = self._resolve_ankiops_binary()
        if binary is None:
            showCritical(
                "Could not find the AnkiOps CLI. Install it with "
                "`pipx install ankiops`, or set `ankiops_path` in "
                "Tools → Add-ons → AnkiOps → Config."
            )
            return

        try:
            cwd = self._collection_dir()
        except ValueError as error:
            showCritical(str(error))
            return
        if cwd is None:
            showCritical(
                "Set `collection_dir` in Tools → Add-ons → AnkiOps → Config "
                "to one collection path, or a list of paths for multiple profiles."
            )
            return

        tooltip(f"Running ankiops {command}…")

        def task() -> subprocess.CompletedProcess[str]:
            return subprocess.run(
                [binary, command],
                cwd=str(cwd),
                capture_output=True,
                text=True,
                check=False,
            )

        def on_done(future: Any) -> None:
            try:
                result = future.result()
            except Exception as error:
                showCritical(f"Failed to run ankiops: {error}")
                return

            output = ((result.stdout or "") + (result.stderr or "")).strip()
            if result.returncode == 0:
                self._show_output(f"ankiops {command} — done", output)
                if command == "fa":
                    self._mw.reset()
            else:
                self._show_output(
                    f"ankiops {command} — failed (exit {result.returncode})", output
                )

        self._mw.taskman.run_in_background(task, on_done)

    def _config(self) -> dict[str, Any]:
        return cast(
            dict[str, Any],
            self._mw.addonManager.getConfig(self._addon_module_name) or {},
        )

    def _resolve_ankiops_binary(self) -> str | None:
        configured = (self._config().get("ankiops_path") or "").strip()
        if configured:
            path = Path(configured).expanduser()
            if path.exists():
                return str(path)

        candidates = [
            shutil.which("ankiops"),
            str(Path.home() / ".local" / "bin" / "ankiops"),
            "/opt/homebrew/bin/ankiops",
            "/usr/local/bin/ankiops",
        ]
        for candidate in candidates:
            if candidate and Path(candidate).exists():
                return candidate
        return None

    def _collection_dir(self) -> Path | None:
        configured = self._config().get("collection_dir", "")
        if isinstance(configured, str):
            configured = configured.strip()
            if not configured:
                return None
            path = Path(configured).expanduser()
            return path if path.is_dir() else None
        if not isinstance(configured, list):
            raise ValueError(
                "`collection_dir` must be a path string or a list of path strings."
            )
        if not configured:
            return None

        profile_name = self._active_profile_name()
        if not profile_name:
            raise ValueError("Could not determine Anki's active profile name.")

        seen: set[Path] = set()
        had_path = False
        for value in configured:
            if not isinstance(value, str):
                raise ValueError(
                    "Every entry in `collection_dir` must be a path string."
                )
            value = value.strip()
            if not value:
                continue
            had_path = True
            path = Path(value).expanduser()
            if not path.is_absolute():
                raise ValueError(
                    f"Every `collection_dir` path must be absolute: {value}"
                )
            path = path.resolve()
            if path in seen:
                continue
            seen.add(path)
            if path.is_dir() and _linked_profile_name(path) == profile_name:
                return path

        if not had_path:
            return None

        raise ValueError(
            f"No configured AnkiOps collection is linked to Anki profile "
            f"'{profile_name}'. Check the `collection_dir` setting, or run "
            "`ankiops init` from the intended collection directory while this "
            "profile is open to relink it."
        )

    def _active_profile_name(self) -> str:
        profile_manager = getattr(self._mw, "pm", None)
        name = getattr(profile_manager, "name", "")
        if callable(name):
            name = name()
        return str(name or "").strip()

    def _show_output(self, title: str, body: str) -> None:
        dialog = QDialog(self._mw)
        dialog.setWindowTitle(title)
        dialog.resize(600, 400)

        layout = QVBoxLayout(dialog)

        view = QPlainTextEdit(dialog)
        view.setReadOnly(True)
        view.setPlainText(body or "(no output)")
        view.setFont(QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont))
        view.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        layout.addWidget(view)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok, dialog)
        buttons.accepted.connect(dialog.accept)
        layout.addWidget(buttons)

        dialog.exec()


def _compact_toolbar_link(link: str) -> str:
    return link.replace("<a ", f'<a style="{_COMPACT_LINK_STYLE}" ', 1)


def _compact_toolbar_pair(left_link: str, right_link: str) -> str:
    return (
        f'<span class="ankiops-toolbar-pair" style="{_COMPACT_GROUP_STYLE}">'
        f"{_compact_toolbar_link(left_link)}"
        f'<span aria-hidden="true" style="{_SEPARATOR_STYLE}">|</span>'
        f"{_compact_toolbar_link(right_link)}"
        "</span>"
    )


def add_toolbar_links(
    links: list[str], toolbar: Any, runner: AnkiOpsCommandRunner
) -> None:
    # Keep this pair between Stats and Sync despite add-on links appended later.
    links.insert(
        4,
        _compact_toolbar_pair(
            toolbar.create_link(
                cmd="ankiops_anki_to_files",
                label="af",
                func=lambda: runner.run("af"),
                tip="ankiops anki-to-files",
                id="ankiops-anki-to-files",
            ),
            toolbar.create_link(
                cmd="ankiops_files_to_anki",
                label="fa",
                func=lambda: runner.run("fa"),
                tip="ankiops files-to-anki",
                id="ankiops-files-to-anki",
            ),
        ),
    )
