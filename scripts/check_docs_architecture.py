#!/usr/bin/env python3
"""Mechanical CI guard for the Four-Layer Repo Documentation Architecture."""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FENCE_RE = re.compile(r"^\s*(```|~~~)")
INLINE_CODE_RE = re.compile(r"`[^`]*`")
LINK_RE = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")
SKIP_PREFIXES = ("http://", "https://", "mailto:", "file://", "#")
MAX_AGENTS_BYTES = 6144


def _strip_code(text: str) -> str:
    out: list[str] = []
    in_fence = False
    for line in text.splitlines():
        if FENCE_RE.match(line):
            in_fence = not in_fence
            continue
        if not in_fence:
            out.append(INLINE_CODE_RE.sub("", line))
    return "\n".join(out)


def _resolve_links(md: Path, errors: list[str]) -> set[Path]:
    targets: set[Path] = set()
    cleaned = _strip_code(md.read_text(encoding="utf-8"))
    for raw in LINK_RE.findall(cleaned):
        href = raw.strip().split()[0].strip("<>").split("#", 1)[0]
        if not href or href.startswith(SKIP_PREFIXES):
            continue
        target = (md.parent / href).resolve()
        if not target.exists():
            errors.append(f"broken relative link in {md.relative_to(ROOT)}: {raw}")
        targets.add(target)
    return targets


def main() -> int:
    errors: list[str] = []
    agents = ROOT / "AGENTS.md"
    claude = ROOT / "CLAUDE.md"
    ledger = ROOT / "docs/README.md"

    if not ledger.exists():
        sys.exit("FAIL: missing docs/README.md")
    if not agents.exists():
        errors.append("missing AGENTS.md")
    else:
        size = agents.stat().st_size
        if size > MAX_AGENTS_BYTES:
            errors.append(f"AGENTS.md exceeds {MAX_AGENTS_BYTES} B cap ({size} B)")
        agents_text = agents.read_text(encoding="utf-8")
        if ledger.resolve() not in _resolve_links(agents, errors):
            errors.append("AGENTS.md does not link to docs/README.md")
        if "git rev-parse --show-superproject-working-tree" not in agents_text:
            errors.append("AGENTS.md missing upward superproject check")
    if not claude.is_symlink() or claude.resolve() != agents.resolve():
        errors.append("CLAUDE.md must be a symlink to AGENTS.md")

    indexed = _resolve_links(ledger, errors)
    tracked = subprocess.check_output(
        ["git", "ls-files", "docs/*.md", "docs/**/*.md"],
        cwd=ROOT,
        text=True,
    ).splitlines()
    checked_docs = [rel for rel in sorted(set(tracked)) if rel != "docs/README.md"]
    for rel in checked_docs:
        doc = (ROOT / rel).resolve()
        if not doc.exists():
            continue
        if doc not in indexed:
            errors.append(f"orphan doc not linked in docs/README.md: {rel}")
        head = "\n".join(doc.read_text(encoding="utf-8").splitlines()[:10])
        if "Status:" not in head or "Authority:" not in head:
            errors.append(f"missing Status:/Authority: within first 10 lines: {rel}")

    if errors:
        print("FAIL:\n- " + "\n- ".join(errors), file=sys.stderr)
        return 1

    print(
        f"OK: AGENTS.md ({agents.stat().st_size} B), docs/README.md, "
        f"and {len(checked_docs)} tracked docs verified"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
