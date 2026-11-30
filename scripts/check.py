#!/usr/bin/env python3
"""Consistency checks for the math4ai articles.

Usage:  python3 scripts/check.py        (exit code 1 if any problem is found)

Checks:
  links     relative links and reference-style link definitions resolve,
            including #anchors (GitHub heading slugs)
  refs      every [text][label] has a matching [label]: definition;
            in GLOSSARY.md, [PN][pM] uses the same number
  sections  "Problem N AI 拓展 §k", "概念入门 §k" and "Step k" (also after a
            [Problem N](...) or [PN](...) link) point to an existing section /
            step; without "Problem N" they mean the same article or AI primer
            (in the last column of SOURCE-ERRATA.md, the article of that
            section) and are an error in other files
  source    articles never mention the external source problem (原题 / 原文 / 原解答)
  math      every line has an even number of unescaped "$"
  tables    every table row has as many cells as its header, and no table row
            contains "\\|" (write norms as \\lVert ... \\rVert inside tables)
  glossary  each definition in a GLOSSARY.md is at most two sentences and
            100 characters (math and code not counted); no term appears in
            two glossaries, and each term is in the glossary of the chapter of
            the earliest Problem it cites (ai-primers/ if it cites none)
  index     each Problem article matches its number, is listed in the root
            README and its chapter README, and has a [pN] definition in its
            chapter's GLOSSARY.md; each chapter and ai-primers/ has a
            GLOSSARY.md linked from the root GLOSSARY.md; each AI primer is
            listed in both indexes
"""
from __future__ import annotations

import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
errors: list[str] = []


def err(path: Path, line: int | None, check: str, msg: str) -> None:
    loc = f"{path.relative_to(ROOT)}:{line}" if line else str(path.relative_to(ROOT))
    errors.append(f"{loc}: [{check}] {msg}")


# ---------------------------------------------------------------- helpers

def prose_lines(text: str):
    """Yield (line_no, line) outside fenced code blocks, with inline code removed."""
    fence = False
    for no, line in enumerate(text.split("\n"), 1):
        if line.lstrip().startswith("```"):
            fence = not fence
            continue
        if not fence:
            yield no, re.sub(r"`[^`]*`", "", line)


def slugify(heading: str) -> str:
    h = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", heading.strip()).lower()
    h = re.sub(r"[^\w\- ]", "", h)
    return h.replace(" ", "-")


def anchors(text: str) -> set[str]:
    seen: Counter[str] = Counter()
    out = set()
    for _, line in prose_lines(text):
        m = re.match(r"#{1,6}\s+(.*)", line)
        if m:
            base = slugify(m.group(1))
            out.add(base if seen[base] == 0 else f"{base}-{seen[base]}")
            seen[base] += 1
    return out


def numbered_sections(text: str, h2_prefix: str) -> set[int]:
    """Numbers k of '### k. ...' headings under the '## <h2_prefix>...' section."""
    nums, inside = set(), False
    for _, line in prose_lines(text):
        if line.startswith("## "):
            inside = line[3:].startswith(h2_prefix)
        elif inside:
            m = re.match(r"###\s+(\d+)\.", line)
            if m:
                nums.add(int(m.group(1)))
    return nums


class Article:
    def __init__(self, path: Path):
        self.path = path
        self.text = path.read_text(encoding="utf-8")
        self.bridge = numbered_sections(self.text, "核心概念入门")
        self.deep_dive = numbered_sections(self.text, "AI 工程深入与拓展")
        self.steps = {int(n) for n in re.findall(r"\*\*Step (\d+)", self.text)}


# ---------------------------------------------------------------- collect files

chapter_dirs = sorted(p for p in ROOT.glob("chapter-*") if p.is_dir())
articles: dict[int, Article] = {}
for d in chapter_dirs:
    for p in sorted(d.glob("[0-9][0-9]-*.md")):
        n = int(p.name[:2])
        if n in articles:
            err(p, None, "index", f"Problem {n} also exists as {articles[n].path.relative_to(ROOT)}")
        articles[n] = Article(p)
primers = sorted(p for p in (ROOT / "ai-primers").glob("*.md")
                 if p.name not in ("README.md", "GLOSSARY.md"))
primer_articles = {p: Article(p) for p in primers}  # for primers' references to their own steps
ERRATA = ROOT / "SOURCE-ERRATA.md"
md_files = sorted(p for p in ROOT.rglob("*.md") if not any(part.startswith(".") for part in p.parts))
anchor_cache: dict[Path, set[str]] = {}


def anchors_of(path: Path) -> set[str]:
    if path not in anchor_cache:
        anchor_cache[path] = anchors(path.read_text(encoding="utf-8"))
    return anchor_cache[path]


# ---------------------------------------------------------------- per-file checks

LINK = re.compile(r"!?\[[^\]]*\]\(([^)\s]*)\)")
REF_DEF = re.compile(r"^\[([^\]]+)\]:\s*(\S+)")
REF_USE = re.compile(r"\]\[([^\]]+)\]")
SECTION_REF = re.compile(
    r"(?:\[(?:Problem |P)(\d+)\]\([^)]*\)|Problem (\d+))?\s*(?:的\s*)?"
    r"(AI 拓展|概念入门)\s*§(\d+)((?:\s*[–、和与-]\s*§?\d+)*)"
)
STEP_REF = re.compile(
    r"(?:\[(?:Problem |P)(\d+)\]\([^)]*\)|Problem (\d+))?\s*(?:的\s*)?"
    r"Step (\d+)((?:\s*[–、和与-]\s*\d+)*)"
)
SOURCE_WORDS = re.compile(r"原题|原文|原解答")
# Ordinary uses of these words that have nothing to do with the source problem.
SOURCE_ALLOWED = {
    "09-comparing-l1-and-l2-norms.md": ["原题能考高分"],  # exam analogy: past exam questions
}


def check_target(path: Path, no: int, target: str) -> None:
    if re.match(r"[a-z]+:", target):  # http:, https:, mailto:
        return
    file_part, _, anchor = target.partition("#")
    dest = (path.parent / file_part).resolve() if file_part else path
    if not dest.exists():
        err(path, no, "links", f"missing file: {target}")
    elif anchor and dest.suffix == ".md" and anchor not in anchors_of(dest):
        err(path, no, "links", f"missing anchor: {target}")


def extra_numbers(tail: str) -> list[int]:
    return [int(n) for n in re.findall(r"\d+", tail)]


def cells(row: str) -> list[str]:
    return [c.strip() for c in re.split(r"(?<!\\)\|", row.strip())[1:-1]]


def resolve(path: Path, no: int, n: str | None, current: Article | None,
            bare_ok: bool, ref: str) -> Article | None:
    """The article a reference points to: Problem n, or else `current`."""
    if n:
        if int(n) not in articles:
            err(path, no, "sections", f"Problem {n} does not exist")
        return articles.get(int(n))
    if current is None and not bare_ok:
        err(path, no, "sections", f"'{ref.strip()}' needs 'Problem N' outside an article")
    return current


def check_refs(path: Path, no: int, text: str, current: Article | None,
               bare_ok: bool = False) -> None:
    """Section and step references in text; bare ones mean `current`."""
    for m in SECTION_REF.finditer(text):
        kind = m.group(3)
        target = resolve(path, no, m.group(1) or m.group(2), current, bare_ok, m.group(0))
        if target is None:
            continue
        have = target.deep_dive if kind == "AI 拓展" else target.bridge
        for k in [int(m.group(4))] + extra_numbers(m.group(5)):
            if k not in have:
                err(path, no, "sections", f"{target.path.name} has no {kind} §{k}")
    for m in STEP_REF.finditer(text):
        target = resolve(path, no, m.group(1) or m.group(2), current, bare_ok, m.group(0))
        if target is None:
            continue
        for k in [int(m.group(3))] + extra_numbers(m.group(4)):
            if k not in target.steps:
                err(path, no, "sections", f"{target.path.name} has no Step {k}")


def check_placement(path: Path, no: int, term: str, sources: str) -> None:
    """A term lives in the glossary of the chapter of the earliest Problem it
    cites; a term that cites no Problem lives in ai-primers/GLOSSARY.md."""
    cited = sorted(int(n) for n in re.findall(r"\[P(\d+)\]\[p\d+\]", sources))
    known = [n for n in cited if n in articles]
    if cited and not known:
        return  # citations of missing Problems are reported by the link checks
    home = articles[known[0]].path.parent if known else ROOT / "ai-primers"
    if home != path.parent:
        why = f"its earliest source is Problem {known[0]}" if known else "it cites no Problem"
        err(path, no, "glossary", f"'{term}' belongs in {home.name}/GLOSSARY.md ({why})")


DEFINITION_HEADERS = ("定义", "含义", "区别")
MAX_SENTENCES, MAX_CHARS = 2, 100
glossary_terms: dict[str, str] = {}  # term -> glossary it appears in


def check_tables(path: Path, lines: list[tuple[int, str]]) -> None:
    """Cell counts, stray '\\|', and (in glossaries) definition length."""
    header: list[str] | None = None
    for i, (no, line) in enumerate(lines):
        if not line.startswith("|"):
            header = None
            continue
        nxt = lines[i + 1][1] if i + 1 < len(lines) else ""
        if header is None and re.match(r"\|\s*:?-{3,}", nxt):
            header = cells(line)
            continue
        if header is None or re.match(r"\|\s*:?-{3,}", line):
            continue
        row = cells(line)
        if "\\|" in line:
            err(path, no, "tables", "'\\|' inside a table row; use \\lVert ... \\rVert")
        if len(row) != len(header):
            err(path, no, "tables", f"row has {len(row)} cells, header has {len(header)}")
            continue
        if path.name != "GLOSSARY.md" or len(header) != 3 or header[1] not in DEFINITION_HEADERS:
            continue
        term, definition = row[0], row[1]
        prose = re.sub(r"\$[^$]*\$", "", definition)
        if definition.count("。") > MAX_SENTENCES:
            err(path, no, "glossary", f"'{term}': more than {MAX_SENTENCES} sentences")
        if len(prose) > MAX_CHARS:
            err(path, no, "glossary", f"'{term}': {len(prose)} characters (max {MAX_CHARS}, math not counted)")
        if path.parent != ROOT:
            where = path.relative_to(ROOT).as_posix()
            if term in glossary_terms and glossary_terms[term] != where:
                err(path, no, "glossary", f"'{term}' is also in {glossary_terms[term]}")
            glossary_terms.setdefault(term, where)
            check_placement(path, no, term, row[2])


for path in md_files:
    text = path.read_text(encoding="utf-8")
    is_article = path.parent in chapter_dirs and re.match(r"\d\d-", path.name)
    current = articles[int(path.name[:2])] if is_article else primer_articles.get(path)
    errata_target: Article | None = None  # article of the current SOURCE-ERRATA.md section
    defs = {m.group(1).lower() for _, l in prose_lines(text) if (m := REF_DEF.match(l))}
    check_tables(path, list(prose_lines(text)))

    for no, line in prose_lines(text):
        # links
        for target in LINK.findall(line):
            check_target(path, no, target)
        if m := REF_DEF.match(line):
            check_target(path, no, m.group(2))
        # reference-style labels
        for label in REF_USE.findall(line):
            if label.lower() not in defs:
                err(path, no, "refs", f"undefined link label [{label}]")
        if path.name == "GLOSSARY.md":
            for a, b in re.findall(r"\[P(\d+)\]\[p(\d+)\]", line):
                if a != b:
                    err(path, no, "refs", f"[P{a}][p{b}] numbers differ")
        # section and step cross-references
        if path == ERRATA:
            if m := re.match(r"## Problem (\d+)", line):
                errata_target = resolve(path, no, m.group(1), None, True, "")
            elif line.startswith("## "):
                errata_target = None
            row = cells(line) if line.startswith("|") else []
            if errata_target and row:
                # The last column locates the fix in this section's article; bare
                # references in the other columns are the source problem's own steps.
                check_refs(path, no, " | ".join(row[:-1]), None, bare_ok=True)
                check_refs(path, no, row[-1], errata_target)
            else:
                check_refs(path, no, line, None, bare_ok=True)
        else:
            check_refs(path, no, line, current)
        # no mention of the source problem in articles
        if is_article:
            stripped = line
            for phrase in SOURCE_ALLOWED.get(path.name, []):
                stripped = stripped.replace(phrase, "")
            if SOURCE_WORDS.search(stripped):
                err(path, no, "source", "article mentions the source problem")
        # balanced $ delimiters
        if len(re.findall(r"(?<!\\)\$", line)) % 2:
            err(path, no, "math", "odd number of $ on this line")


# ---------------------------------------------------------------- index checks

root_readme = (ROOT / "README.md").read_text(encoding="utf-8")
root_glossary = (ROOT / "GLOSSARY.md").read_text(encoding="utf-8")
primer_readme = (ROOT / "ai-primers" / "README.md").read_text(encoding="utf-8")


def read_if_exists(path: Path) -> str:
    return path.read_text(encoding="utf-8") if path.exists() else ""


for d in chapter_dirs + [ROOT / "ai-primers"]:
    rel = d.relative_to(ROOT).as_posix()
    if not (d / "GLOSSARY.md").exists():
        err(d, None, "index", "directory has no GLOSSARY.md")
    elif f"(./{rel}/GLOSSARY.md)" not in root_glossary:
        err(d / "GLOSSARY.md", None, "index", "not linked from the root GLOSSARY.md")

for d in chapter_dirs:
    if not (d / "README.md").exists():
        err(d, None, "index", "chapter has no README.md")
    elif f"./{d.name}/" not in root_readme:
        err(d / "README.md", None, "index", "chapter is not linked from the root README")

for n, art in sorted(articles.items()):
    rel = art.path.relative_to(ROOT).as_posix()
    if not re.search(rf"^## 实践练习 \(Problem {n}\)\s*$", art.text, re.M):
        err(art.path, None, "index", f"missing heading '## 实践练习 (Problem {n})'")
    if f"./{rel}" not in root_readme:
        err(art.path, None, "index", "not linked from the root README")
    chapter_readme = art.path.parent / "README.md"
    if chapter_readme.exists() and f"./{art.path.name}" not in chapter_readme.read_text(encoding="utf-8"):
        err(art.path, None, "index", "not listed in its chapter README")
    chapter_glossary = read_if_exists(art.path.parent / "GLOSSARY.md")
    if not re.search(rf"^\[p{n}\]:\s*\./{re.escape(art.path.name)}\s*$", chapter_glossary, re.M):
        err(art.path, None, "index",
            f"{art.path.parent.name}/GLOSSARY.md has no '[p{n}]: ./{art.path.name}' definition")

for p in primers:
    if f"./{p.name}" not in primer_readme:
        err(p, None, "index", "not listed in ai-primers/README.md")
    if f"./ai-primers/{p.name}" not in root_readme:
        err(p, None, "index", "not linked from the root README")


# ---------------------------------------------------------------- report

for e in errors:
    print(e)
print(f"\nchecked {len(md_files)} files ({len(articles)} problems, {len(primers)} primers): "
      f"{len(errors)} problem(s)")
sys.exit(1 if errors else 0)
