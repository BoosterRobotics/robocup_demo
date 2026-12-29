"""Validate local inline Markdown links and GitHub-style section anchors offline."""

import re
import unicodedata
from html import unescape
from pathlib import Path
from urllib.parse import unquote, urlsplit

LINK = re.compile(r'\]\((<[^>\n]+>|[^)\s]+)(?:\s+"[^"\n]*")?\)')
HEADING = re.compile(r"^ {0,3}#{1,6}\s+(.+?)\s*$")


def prose(text):
    """Skip fenced examples: a shell comment is not a Markdown heading."""
    fence = ""
    for n, line in enumerate(text.splitlines(), 1):
        match = re.match(r"^ {0,3}(`{3,}|~{3,})", line)
        if match:
            if not fence:
                fence = match[1]
            elif match[1].startswith(fence) and not line[match.end() :].strip():
                fence = ""
        elif not fence:
            yield n, line


def anchors(path: Path):
    used = set()
    for _, line in prose(path.read_text(encoding="utf-8")):
        used.update(re.findall(r'<a\s+(?:name|id)=["\']([^"\']+)', line))
        match = HEADING.match(line)
        if not match:
            continue
        title = re.sub(r"\s+#+$", "", match[1])
        title = unescape(re.sub(r"\[([^]]+)\]\([^)]+\)", r"\1", title)).lower()
        base = "".join(c for c in title if c in " -_" or unicodedata.category(c)[0] in "LMN").replace(
            " ", "-"
        )
        name = base
        index = 0
        while name in used:
            index += 1
            name = f"{base}-{index}"
        used.add(name)
    return used


def check_links(path, text, public_paths):
    sections = {}
    for number, line in prose(text):
        for link in LINK.findall(line):
            link = link.removeprefix("<").removesuffix(">")
            url = urlsplit(link)
            if url.scheme or url.netloc:
                continue
            target = (path.parent / unquote(url.path)).resolve() if url.path else path
            if target not in public_paths or not target.exists():
                yield f"line {number}: unresolved local link: {link}"
            elif url.fragment and target.suffix == ".md" and target.is_file():
                if target not in sections:
                    sections[target] = anchors(target)
                if unquote(url.fragment) not in sections[target]:
                    yield f"line {number}: unresolved section: {link}"
