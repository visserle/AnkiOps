"""Markdown to HTML converter for Anki import."""

import re
from typing import Any, cast

import mistune
from mistune.plugins.formatting import mark, strikethrough, subscript, superscript
from mistune.plugins.table import table
from mistune.util import escape as escape_text
from pygments import highlight
from pygments.formatters import HtmlFormatter
from pygments.lexers import get_lexer_by_name
from pygments.util import ClassNotFound

from ankiops.arrow_syntax import ARROWS_TO_HTML, replace_arrows
from ankiops.collection import LOCAL_MEDIA_DIR
from ankiops.math_delimiters import (
    normalize_escaped_math_delimiters,
    preserve_math_delimiters_plugin,
)

_IMG_WIDTH_RE = re.compile(r'(<img src="[^"]*" alt="[^"]*")>\{width=(\d+)\}')
# Rewrite [text](url_with_(parens)) to [text](<url>) so mistune doesn't
# misparse balanced parentheses in link destinations
_LINK_WITH_PARENS_RE = re.compile(
    r"\[([^\]]*)\]\("
    r"([^)<>]*\([^)]*\)[^)<>]*)"
    r"\)"
)
_PYGMENTS_FORMATTER = HtmlFormatter(nowrap=True)


class AnkiRenderer(mistune.HTMLRenderer):
    """Custom mistune renderer producing Anki-compatible HTML.

    Only overrides methods where Anki's HTML model differs from standard:
    - No <p> wrapping (Anki uses <br> between blocks).
    - leading media/ segment stripping on images
    - --> and ==> arrow replacements
    - Syntax highlighting via Pygments
    """

    def __init__(self) -> None:
        super().__init__(escape=False, allow_harmful_protocols=True)

    def __call__(self, tokens: Any, state: Any) -> str:
        parts = list(self.iter_tokens(tokens, state))
        return self._join_blocks(parts)

    def _join_blocks(self, parts: list[str]) -> str:
        """Join block-level HTML parts with <br> separators (Anki style)."""
        output = []
        for part in parts:
            if part == "":
                output.append("<br>")
            elif part:
                if output:
                    output.append("<br>")
                output.append(part)
        html = "".join(output)
        html = re.sub(r"(</h[1-6]>)(<br>)+", r"\1", html)
        html = re.sub(r"(<br>){3,}", "<br><br>", html)
        return html

    def text(self, text: str) -> str:
        return replace_arrows(text, ARROWS_TO_HTML)

    def heading(self, text: str, level: int, **attrs: Any) -> str:
        return f"<h{level}>{text}</h{level}>"

    def softbreak(self) -> str:
        return "<br>"

    def paragraph(self, text: str) -> str:
        return text

    def image(self, text: str, url: str, title: str | None = None) -> str:
        if url.startswith(f"{LOCAL_MEDIA_DIR}/"):
            url = url[len(LOCAL_MEDIA_DIR) + 1 :]
        return '<img src="' + url + '" alt="' + text + '">'

    def block_code(self, code: str, info: str | None = None) -> str:
        code = code.rstrip("\n")
        if not code.strip():
            return ""

        if info:
            lang = info.strip().split(None, 1)[0]
            if lang.lower() == "mermaid":
                return (
                    '<pre><code class="language-mermaid">'
                    + escape_text(code)
                    + "</code></pre>"
                )
            try:
                lexer = get_lexer_by_name(lang)
                highlighted = cast(str, highlight(code, lexer, _PYGMENTS_FORMATTER))
                return (
                    f'<pre><code class="language-{lang}">'
                    + highlighted
                    + "</code></pre>"
                )
            except ClassNotFound:
                pass
        return "<pre><code>" + escape_text(code) + "</code></pre>"


class MarkdownToHTML:
    """Convert Markdown back to HTML for Anki."""

    def __init__(self) -> None:
        self._md = mistune.create_markdown(
            renderer=AnkiRenderer(),
            plugins=[
                mark,
                table,
                strikethrough,
                superscript,
                subscript,
                preserve_math_delimiters_plugin,
            ],
        )

    def convert(self, markdown: str) -> str:
        """Convert markdown string to HTML."""
        if not markdown or not markdown.strip():
            return ""

        # Normalize NBSP to space
        markdown = markdown.replace("\u00a0", " ")
        markdown = normalize_escaped_math_delimiters(markdown)

        markdown = _LINK_WITH_PARENS_RE.sub(r"[\1](<\2>)", markdown)
        html: str = self._md(markdown)  # type: ignore[assignment]
        html = _IMG_WIDTH_RE.sub(r'\1 style="width: \2px;">', html)

        # Fix blank line preservation after lists
        # Mistune loses blank lines after lists - add extra <br> to compensate
        # Pattern: </ol> or </ul> followed by newline then <br>, make it <br><br>
        html = re.sub(r"(</(?:ol|ul)>)\n(<br>)", r"\1\n<br>\2", html)

        # Unescape characters that were explicitly escaped in HTMLToMarkdown
        # to ensure roundtrip stability for our dialect-specific markers.
        # Mistune unescapes most things but can be conservative.
        html = html.replace("\\+", "+").replace("\\#", "#").replace("\\*", "*")

        return html
