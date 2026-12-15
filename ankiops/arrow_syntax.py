"""Convert AnkiOps' textual arrow shortcuts without changing fenced code."""

from __future__ import annotations

import re
from collections.abc import Iterable

ARROWS_TO_HTML = (("==>", "\u21d2"), ("-->", "\u2192"), ("=/=", "\u2260"))
ARROWS_TO_MARKDOWN = tuple((value, key) for key, value in ARROWS_TO_HTML)

_FENCE_OPEN_RE = re.compile(r"^ {0,3}(`{3,}|~{3,})")


def replace_arrows(text: str, replacements: Iterable[tuple[str, str]]) -> str:
    """Apply arrow substitutions to normal text."""
    for source, replacement in replacements:
        text = text.replace(source, replacement)
    return text


def replace_arrows_outside_fenced_code(
    markdown: str,
    replacements: Iterable[tuple[str, str]],
) -> str:
    """Apply arrow substitutions to Markdown, leaving fenced code untouched."""
    replacements = tuple(replacements)
    output: list[str] = []
    fence_char: str | None = None
    fence_length = 0

    for line in markdown.splitlines(keepends=True):
        content = line.rstrip("\r\n")
        if fence_char is not None:
            closing_fence = re.fullmatch(
                rf" {{0,3}}{re.escape(fence_char)}{{{fence_length},}}[ \t]*",
                content,
            )
            if closing_fence:
                fence_char = None
            output.append(line)
            continue

        opening_fence = _FENCE_OPEN_RE.match(content)
        if opening_fence:
            marker = opening_fence.group(1)
            fence_char = marker[0]
            fence_length = len(marker)
            output.append(line)
            continue

        output.append(replace_arrows(line, replacements))

    return "".join(output)
