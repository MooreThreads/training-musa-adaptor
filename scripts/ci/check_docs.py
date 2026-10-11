"""Check repository Markdown links and current Python/TOML examples offline.

Dated archives may reference external evidence directories. Current guides must
be readable from a standalone checkout. Historical code snippets are evidence,
so only current examples are syntax-checked.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path
from urllib.parse import unquote, urlsplit

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib

ROOT = Path(__file__).resolve().parents[2]


def headings(path: Path) -> set[str]:
    anchors: set[str] = set()
    counts: dict[str, int] = {}
    for heading in re.findall(r"^#{1,6}\s+(.+?)\s*#*$", path.read_text(), re.MULTILINE):
        slug = "".join(c for c in heading.lower() if c.isalnum() or c in "_- ").replace(
            " ", "-"
        )
        count = counts.get(slug, 0)
        counts[slug] = count + 1
        anchors.add(f"{slug}-{count}" if count else slug)
    return anchors


def main() -> int:
    paths = set(ROOT.glob("*.md"))
    for directory in ("docs", "examples", "scripts", "tests"):
        paths.update((ROOT / directory).rglob("*.md"))
    errors: list[str] = []
    snippets = 0
    for path in sorted(paths):
        relative = path.relative_to(ROOT)
        archived = relative.parts[:2] == ("docs", "archive")
        content = path.read_text()
        for url in re.findall(r"\]\(([^)\s]+)\)", content):
            parsed = urlsplit(url)
            if parsed.scheme or parsed.netloc:
                continue
            target = (
                (path.parent / unquote(parsed.path)).resolve() if parsed.path else path
            )
            if not target.is_relative_to(ROOT):
                if not archived:
                    errors.append(f"{relative}: external local dependency: {url}")
                continue
            if not target.exists():
                errors.append(f"{relative}: missing target: {url}")
            elif parsed.fragment and target.suffix == ".md":
                if unquote(parsed.fragment) not in headings(target):
                    errors.append(f"{relative}: missing heading: {url}")
        if archived:
            continue
        for language, code in re.findall(
            r"```(python|toml)\n(.*?)```", content, re.DOTALL
        ):
            snippets += 1
            try:
                if language == "python":
                    compile(code, str(relative), "exec")
                else:
                    tomllib.loads(code)
            except (SyntaxError, tomllib.TOMLDecodeError) as exc:
                errors.append(f"{relative}: invalid {language} example: {exc}")
    if errors:
        print("\n".join(errors), file=sys.stderr)
        return 1
    print(
        f"Documentation: {len(paths)} files, local links and {snippets} examples checked"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
