"""AnkiOps Anki add-on entrypoint."""

from __future__ import annotations

from typing import Any


def _setup() -> None:
    from aqt import gui_hooks, mw

    from .highlights import add_highlight_shortcut
    from .host import AnkiOpsConnectHost
    from .reviewer_highlight import add_reviewer_highlight_shortcut
    from .reviewer_open_markdown import (
        add_browser_open_markdown_shortcut,
        add_reviewer_open_markdown_shortcut,
    )
    from .toolbar import AnkiOpsCommandRunner, add_toolbar_links

    toolbar_runner = AnkiOpsCommandRunner(mw=mw, addon_module_name=__name__)
    connect_host = AnkiOpsConnectHost(
        get_collection=lambda: mw.col,
        run_on_main=mw.taskman.run_on_main,
    )

    def on_toolbar_init(links: list[Any], toolbar: Any) -> None:
        add_toolbar_links(links, toolbar, toolbar_runner)

    def start_ankiops_connect() -> None:
        connect_host.start()

    gui_hooks.top_toolbar_did_init_links.append(on_toolbar_init)
    gui_hooks.editor_did_init_shortcuts.append(add_highlight_shortcut)
    if hasattr(gui_hooks, "profile_did_open"):
        gui_hooks.profile_did_open.append(start_ankiops_connect)
    else:
        start_ankiops_connect()

    add_reviewer_highlight_shortcut()
    add_reviewer_open_markdown_shortcut(
        mw=mw,
        get_collection_dir=toolbar_runner.collection_dir,
    )
    add_browser_open_markdown_shortcut(
        mw=mw,
        get_collection_dir=toolbar_runner.collection_dir,
    )


try:
    _setup()
except ModuleNotFoundError as error:
    if error.name != "aqt":
        raise
