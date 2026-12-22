from __future__ import annotations

from html.parser import HTMLParser
from typing import Any, Mapping

from ..records import clean_text


class _TextHTMLParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []

    def handle_data(self, data: str) -> None:
        self.parts.append(data)


def html_to_text(value: Any) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        return None
    parser = _TextHTMLParser()
    parser.feed(value)
    parser.close()
    text = clean_text(" ".join(parser.parts))
    return text or None


def nested(value: Any, *keys: str, default: Any = None) -> Any:
    current = value
    for key in keys:
        if not isinstance(current, Mapping) or key not in current:
            return default
        current = current[key]
    return current


def inverted_index_to_text(index: Any) -> tuple[str | None, list[str]]:
    if index is None:
        return None, []
    if not isinstance(index, Mapping):
        return None, ["Abstract inverted index was malformed and was not reconstructed"]
    positioned: dict[int, str] = {}
    malformed = False
    for token, positions in index.items():
        if not isinstance(token, str) or not isinstance(positions, list):
            malformed = True
            continue
        for position in positions:
            if isinstance(position, bool) or not isinstance(position, int) or position < 0:
                malformed = True
                continue
            if position in positioned:
                malformed = True
                continue
            positioned[position] = token
    if not positioned:
        return None, ["Abstract inverted index contained no usable text"] if malformed else []
    text = clean_text(" ".join(positioned[position] for position in sorted(positioned)))
    warnings = ["Abstract inverted index had malformed or duplicate positions"] if malformed else []
    return text or None, warnings


def quote_search_value(value: str) -> str:
    return '"' + value.replace('"', '""') + '"'
