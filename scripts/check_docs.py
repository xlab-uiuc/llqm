"""Check local Markdown and HTML file links in project docs without network access.

Discover files from the working tree so tracked and untracked documentation
use the same check. External URLs and heading fragments are not validated.
"""

from html import unescape
from html.parser import HTMLParser
from pathlib import Path
import re
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]
# Include archived plans and migration notes, but not private paper checkouts
# or generated experiment outputs.
DOCUMENT_DIRS = ("docs", "examples", ".github", "qem_profiler/docs")


def documents(root: Path) -> list[Path]:
    """Find project Markdown files, independently of Git staging or tracking."""
    paths = set(root.glob("*.md"))
    for directory in DOCUMENT_DIRS:
        paths.update((root / directory).rglob("*.md"))
    return sorted(path for path in paths if path.is_file())


class HTMLLinks(HTMLParser):
    """Collect HTML links and image sources, including theme-specific logos."""

    def __init__(self):
        super().__init__()
        self.targets = []

    def handle_starttag(self, tag, attrs):
        for name, value in attrs:
            if not value:
                continue
            if name in ("href", "src"):
                self.targets.append(value)
            elif name == "srcset":
                # Each image candidate is a URL followed by an optional size.
                self.targets.extend(item.strip().split()[0] for item in value.split(",") if item.strip())


def link_targets(content: str) -> list[str]:
    """Extract inline/reference Markdown links and HTML sources outside code."""
    content = re.sub(r"(?ms)^ {0,3}(`{3,}|~{3,})[^\n]*\n.*?^ {0,3}\1[ \t]*$", "", content)
    content = re.sub(r"(`+).*?\1", "", content, flags=re.DOTALL)
    content = re.sub(r"<!--.*?-->", "", content, flags=re.DOTALL)
    # Angle-bracket destinations allow spaces; ordinary destinations end at
    # whitespace or the closing parenthesis. Optional link titles are ignored.
    inline = re.findall(r"\]\(\s*(?:<([^>]+)>|([^\s)]+))", content)
    references = re.findall(r"^ {0,3}\[[^\]\n]+\]:[ \t]*(?:<([^>]+)>|(\S+))", content, re.MULTILINE)
    targets = [unescape(angled or plain) for angled, plain in inline + references]
    html = HTMLLinks()
    html.feed(content)
    return targets + html.targets


def check_document(document: Path, root: Path) -> list[str]:
    """Report missing local destinations relative to the referring document."""
    errors = []
    for target in link_targets(document.read_text()):
        url = urlsplit(target)
        if url.scheme or url.netloc or not url.path:
            continue
        path = unquote(url.path)
        destination = root / path.lstrip("/") if path.startswith("/") else document.parent / path
        if not destination.exists():
            errors.append(f"{document.relative_to(root)}: missing {target}")
    return errors


def main():
    """Fail if a project document points to a missing local file or image."""
    paths = documents(ROOT)
    errors = [error for document in paths for error in check_document(document, ROOT)]
    if errors:
        raise SystemExit("\n".join(errors))
    print(f"Checked local file and image links in {len(paths)} project documents.")


if __name__ == "__main__":
    main()
