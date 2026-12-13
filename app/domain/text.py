"""Pure text helpers: HTML to plain text, whitespace cleanup, truncation."""

import html
import re
from html.parser import HTMLParser

_BLOCK_TAGS = {
    "p", "div", "br", "li", "ul", "ol", "h1", "h2", "h3", "h4", "h5", "h6", "tr", "section",
    "article", "header", "footer", "blockquote", "pre", "table",
}  # fmt: skip
_SKIP_TAGS = {"script", "style", "head", "title", "noscript"}
_SPACES = re.compile(r"[ \t ​]+")
_BLANK_LINES = re.compile(r"\n\s*\n+")


class _TextExtractor(HTMLParser):
    """Collect the text of an HTML fragment, one line per block element, bullets for items."""

    def __init__(self) -> None:
        """Start with an empty buffer."""
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self._skip = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        """Open a block (new line), a list item (bullet) or a skipped element.

        Args:
            tag: Tag name.
            attrs: Tag attributes (unused).
        """
        if tag in _SKIP_TAGS:
            self._skip += 1
        elif tag == "li":
            self.parts.append("\n- ")
        elif tag in _BLOCK_TAGS:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        """Close a block (new line) or a skipped element.

        Args:
            tag: Tag name.
        """
        if tag in _SKIP_TAGS:
            self._skip = max(0, self._skip - 1)
        elif tag in _BLOCK_TAGS and tag != "li":  # the next item opens its own line
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        """Keep text outside skipped elements.

        Args:
            data: Text node content.
        """
        if not self._skip:
            self.parts.append(data)


def clean_whitespace(text: str) -> str:
    """Collapse runs of spaces, trim every line and keep at most one blank line in a row.

    Args:
        text: Any text.

    Returns:
        The cleaned text, without leading or trailing whitespace.
    """
    lines = [_SPACES.sub(" ", line).strip() for line in text.replace("\r", "").split("\n")]
    return _BLANK_LINES.sub("\n\n", "\n".join(lines)).strip()


def html_to_text(fragment: str, escaped: bool = False) -> str:
    """Convert an HTML fragment to readable plain text.

    Args:
        fragment: HTML (as served by the boards).
        escaped: The HTML is itself entity-escaped (Greenhouse ``content``): unescape it first.

    Returns:
        Plain text with one line per block, ``- `` bullets for list items, entities decoded.
    """
    source = html.unescape(fragment) if escaped else fragment
    parser = _TextExtractor()
    parser.feed(source)
    parser.close()
    return clean_whitespace("".join(parser.parts))


def truncate(text: str, max_chars: int) -> tuple[str, bool]:
    """Cut text to at most ``max_chars`` characters, on a line or word boundary when possible.

    Args:
        text: The text.
        max_chars: Maximum length (> 0).

    Returns:
        The possibly shortened text and whether it was cut.
    """
    if len(text) <= max_chars:
        return text, False
    cut = text[:max_chars]
    boundary = max(cut.rfind("\n"), cut.rfind(" "))
    if boundary > max_chars // 2:
        cut = cut[:boundary]
    return cut.rstrip(), True
