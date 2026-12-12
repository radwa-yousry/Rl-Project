"""Check Markdown relative links and back-ticked repository paths."""
from __future__ import annotations

import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
LINK_RE = re.compile(r"\]\(([^)#]+)(?:#[^)]+)?\)")
CODE_RE = re.compile(r"`([^`\n]+)`")
PATH_PREFIXES = (
    "src/",
    "experiments/",
    "tests/",
    "docs/",
    "results/",
    "reports/",
    "app/",
    "configs/",
    "data/",
)


def main() -> int:
    broken = []
    for md_path in sorted(ROOT.rglob("*.md")):
        if ".git" in md_path.parts:
            continue
        try:
            text = md_path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            raw = md_path.read_bytes()
            if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
                text = raw.decode("utf-16")
            else:
                text = raw.decode("cp1252")
        for link in LINK_RE.findall(text):
            link = link.strip()
            if "://" in link or link.startswith("mailto:"):
                continue
            target = (md_path.parent / link).resolve()
            if not target.exists():
                broken.append(f"{md_path.relative_to(ROOT)}: link {link}")

        for code in CODE_RE.findall(text):
            candidate = code.strip().strip(".,")
            candidate = candidate.split()[0] if candidate else ""
            if "*" in candidate or "<" in candidate or ">" in candidate or candidate.startswith("-"):
                continue
            if candidate.startswith(PATH_PREFIXES):
                candidate_path = ROOT / candidate
                if not candidate_path.exists():
                    broken.append(
                        f"{md_path.relative_to(ROOT)}: backticked path {candidate}"
                    )

    if broken:
        print("\n".join(broken))
        print(f"{len(broken)} broken")
        return 1
    print("0 broken")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
