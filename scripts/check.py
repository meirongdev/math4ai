#!/usr/bin/env python3
"""Consistency checks for the math4ai articles.

Usage:
  python3 scripts/check.py                  run all checks (exit code 1 if any problem is found)
  python3 scripts/check.py --refs [PATH ...]
        list every "AI 拓展 §k" / "概念入门 §k" / "Step k" reference (bare ones included)
        with the heading it points to, as "file:line  …context ref  →  heading", so a
        reviewer can confirm each target is about what the sentence says. PATH is a .md
        file or a directory; no PATH means all files. Always exits 0.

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
  skeleton  in each Problem article the H2 sections that are present come in the
            order 核心概念入门 → 数学符号说明 → 实践练习 → AI 工程深入与拓展 (only the
            first is optional, no other H2), 实践练习 has a "**难度等级**" line and a
            "#### 逐步解析" heading, and the article ends with the
            "> **核心要点 (Key Takeaway)**:" blockquote; the 难度等级 line and the
            Key Takeaway's first line end with two spaces
  diagram   in ```text blocks, nothing that has to line up with other lines
            follows CJK or full-width text on the same line: no box drawing (except
            plain horizontals), | + ^ ▲ ▼ ↑ ↓ ("||x||", a sign "+1" and a power "W^T"
            are exempt), and no further column after a gap of 3+ spaces; blocks of
            program output (right after a code block or a label such as 运行输出：) are
            not checked
  terms     no wording from TERMS (积木, 零变元, 破坏对称性破缺, 点乘) outside AGENTS.md,
            except the phrases listed in TERMS_ALLOWED
  chapter-words
            Problem articles do not say 上一章 / 下一章 / 后续章节 / 本章节, and
            chapter 1 articles not 本章 either (there it meant a single problem)
  budget    each article bullet in the root README is a single line with at most
            60 characters after the link (markup dropped, math roughly as rendered)

Warnings (printed separately, not counted in the exit code):
  budget    a Key Takeaway first paragraph over 200 characters; an article over
            40,000 bytes
"""
from __future__ import annotations

import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
errors: list[str] = []
warnings: list[str] = []


def loc(path: Path, line: int | None) -> str:
    rel = path.relative_to(ROOT) if path.is_relative_to(ROOT) else path
    return f"{rel}:{line}" if line else str(rel)


def err(path: Path, line: int | None, check: str, msg: str) -> None:
    errors.append(f"{loc(path, line)}: [{check}] {msg}")


def warn(path: Path, line: int | None, check: str, msg: str) -> None:
    warnings.append(f"{loc(path, line)}: [{check}] {msg}")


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


def diagram_lines(text: str):
    """Yield (line_no, line) inside ```text fenced blocks, except program output: a
    block right after a code block or after a label line such as "运行输出：" / "Output:"."""
    lang, output, prev = None, False, ""
    for no, line in enumerate(text.split("\n"), 1):
        stripped = line.strip()
        if stripped.startswith("```"):
            if lang is None:
                lang = stripped[3:].strip()
                output = prev == "```" or bool(OUTPUT_LABEL.search(prev))
            else:
                lang = None
            prev = stripped
            continue
        if lang == "text" and not output:
            yield no, line
        if stripped:
            prev = stripped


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


def collapse_links(text: str) -> str:
    return re.sub(r"!?\[([^\]]*)\]\([^)]*\)", r"\1", text)


def visible_len(text: str) -> int:
    """Rough rendered length: links and bold dropped, inline math reduced to its symbols."""
    def math(m: re.Match) -> str:
        return re.sub(r"\\[a-zA-Z]+|[{}\\^_ ]", "", m.group(1))
    text = re.sub(r"\$([^$]*)\$", math, collapse_links(text))
    return len(re.sub(r"\*\*|`", "", text).strip())


def numbered_sections(text: str, h2_prefix: str) -> dict[int, str]:
    """{k: heading} of the '### k. ...' headings under the '## <h2_prefix>...' section."""
    nums, inside = {}, False
    for _, line in prose_lines(text):
        if line.startswith("## "):
            inside = line[3:].startswith(h2_prefix)
        elif inside:
            m = re.match(r"###\s+((\d+)\..*)", line)
            if m:
                nums.setdefault(int(m.group(2)), m.group(1).strip())
    return nums


def step_titles(text: str) -> dict[int, str]:
    """{k: title} of the bold '**Step k...**' labels; those that start a line win."""
    steps: dict[int, str] = {}
    for pattern in (r"^\*\*(Step (\d+)[^\n]*?)(?:\*\*|$)", r"\*\*(Step (\d+)[^\n]*?)(?:\*\*|$)"):
        for m in re.finditer(pattern, text, re.M):
            steps.setdefault(int(m.group(2)), m.group(1).strip())
    return steps


class Article:
    def __init__(self, path: Path):
        self.path = path
        self.text = path.read_text(encoding="utf-8")
        self.bridge = numbered_sections(self.text, "核心概念入门")
        self.deep_dive = numbered_sections(self.text, "AI 工程深入与拓展")
        self.steps = step_titles(self.text)

    def label(self) -> str:
        return f"P{int(self.path.name[:2])}" if re.match(r"\d\d-", self.path.name) else self.path.stem

    def headings(self, kind: str) -> dict[int, str]:
        return {"AI 拓展": self.deep_dive, "概念入门": self.bridge, "Step": self.steps}[kind]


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


def is_problem(path: Path) -> bool:
    return path.parent in chapter_dirs and bool(re.match(r"\d\d-", path.name))


def article_of(path: Path) -> Article | None:
    """The Problem article or AI primer that bare references in `path` mean."""
    return articles.get(int(path.name[:2])) if is_problem(path) else primer_articles.get(path)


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
# Wordings to avoid (regex -> what to write instead).
TERMS = {
    "积木": 'keep "building blocks" in English',
    "零变元": "write 单位元 (identity element)",
    "破坏对称性破缺": "a double negative: write 无法打破对称性",
    "(?<![逐浮])点乘": "write 点积 (dot product) or 逐元素乘法 (element-wise multiplication)",
}
# Phrases that use a TERMS wording legitimately, e.g. to explain why it is avoided.
TERMS_ALLOWED = {
    "GLOSSARY.md": ["不译作“积木”"],
    "chapter-01-vector-foundations/GLOSSARY.md": ["不译作“积木”"],
    "chapter-02-dot-product/28-dot-product-vs-element-wise-multiplication.md": ["称作“点乘”"],
    "chapter-03-matrix-multiplication/31-multiply-2x2-matrices.md": ["混称为“点乘”"],
    "chapter-03-matrix-multiplication/GLOSSARY.md": ["叫“点乘”"],
}
CHAPTER_WORDS = {  # word -> what to write instead, in Problem articles
    "本章节": "本题 / 本文",
    "上一章": "上一题 or a [Problem N](...) link",
    "下一章": '"后续 Problem" or a link',
    "后续章节": '"后续 Problem" or a link',
}
CHAPTER_WORDS_RE = re.compile("|".join(CHAPTER_WORDS))
CHAPTER1_WORDS_RE = re.compile("|".join(CHAPTER_WORDS) + "|本章")  # 本章节 is tried first
SKELETON = ("核心概念入门", "数学符号说明", "实践练习", "AI 工程深入与拓展")
TAKEAWAY = "> **核心要点 (Key Takeaway)**:"
TAKEAWAY_MAX, ARTICLE_MAX_BYTES, README_BULLET_MAX = 200, 40_000, 60
OUTPUT_LABEL = re.compile(r"(输出|运行结果|[Oo]utput)(结果)?(如下)?\s*[:：]$")  # e.g. 运行输出：
# Box drawing that is not a plain horizontal line, plus vertical arrows.
HORIZONTAL = set("─━┄┅┈┉╌╍═╴╶╸╺╼╾")
VERTICAL_ARROWS = set("▲▼△▽↑↓↕")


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


def find_refs(path: Path, no: int, text: str, current: Article | None, bare_ok: bool):
    """Yield (match, kind, target, k) for each section and step reference in text;
    kind is "AI 拓展", "概念入门" or "Step", and bare references mean `current`."""
    for m in SECTION_REF.finditer(text):
        target = resolve(path, no, m.group(1) or m.group(2), current, bare_ok, m.group(0))
        if target is not None:
            for k in [int(m.group(4))] + extra_numbers(m.group(5)):
                yield m, m.group(3), target, k
    for m in STEP_REF.finditer(text):
        target = resolve(path, no, m.group(1) or m.group(2), current, bare_ok, m.group(0))
        if target is not None:
            for k in [int(m.group(3))] + extra_numbers(m.group(4)):
                yield m, "Step", target, k


def ref_segments(path: Path, text: str):
    """Yield (line_no, text, current, bare_ok): the pieces of each line to scan for
    references, with the article that bare references in them mean."""
    current = article_of(path)
    errata_target: Article | None = None  # article of the current SOURCE-ERRATA.md section
    for no, line in prose_lines(text):
        if path != ERRATA:
            yield no, line, current, False
            continue
        if m := re.match(r"## Problem (\d+)", line):
            errata_target = resolve(path, no, m.group(1), None, True, "")
        elif line.startswith("## "):
            errata_target = None
        row = cells(line) if line.startswith("|") else []
        if errata_target and row:
            # The last column locates the fix in this section's article; bare
            # references in the other columns are the source problem's own steps.
            yield no, " | ".join(row[:-1]), None, True
            yield no, row[-1], errata_target, False
        else:
            yield no, line, None, True


def check_refs(path: Path, text: str) -> None:
    for no, segment, current, bare_ok in ref_segments(path, text):
        for _, kind, target, k in find_refs(path, no, segment, current, bare_ok):
            if k not in target.headings(kind):
                what = f"Step {k}" if kind == "Step" else f"{kind} §{k}"
                err(path, no, "sections", f"{target.path.name} has no {what}")


def report_refs(paths: list[Path]) -> None:
    """--refs mode: print each reference with the heading it points to."""
    for path in paths:
        current = article_of(path)
        for no, segment, cur, bare_ok in ref_segments(path, path.read_text(encoding="utf-8")):
            for m, kind, target, k in find_refs(path, no, segment, cur, bare_ok):
                if kind == "Step" and segment[:m.start()] == "**":
                    continue  # the step's own label
                context = collapse_links(segment[:m.start()])[-20:].lstrip()
                ref = collapse_links(m.group(0)).rstrip()
                where = "" if target is current else f"{target.label()} "
                heading = target.headings(kind).get(k, f"(no {'Step ' if kind == 'Step' else '§'}{k})")
                print(f"{loc(path, no)}  …{context}{ref}  →  {where}{heading}")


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


def check_skeleton(path: Path, text: str) -> None:
    """Section order and required parts of a Problem article (see the docstring)."""
    order: list[int] = []  # SKELETON indices of the H2 headings, in file order
    section = None
    steps = difficulty = False
    for no, line in prose_lines(text):
        if line.startswith("## "):
            title = line[3:].strip()
            section = next((i for i, s in enumerate(SKELETON) if title.startswith(s)), None)
            if section is None:
                err(path, no, "skeleton", f"'## {title}' is not a skeleton section")
            elif order and section <= order[-1]:
                err(path, no, "skeleton", f"'## {SKELETON[section]}' comes after "
                    f"'## {SKELETON[order[-1]]}' (order: {' → '.join(SKELETON)})")
            else:
                order.append(section)
        elif line.startswith("#### 逐步解析") and section == 2:
            steps = True
        elif line.startswith("**难度等级**") and section == 2:
            difficulty = True
            if not line.endswith("  "):
                err(path, no, "skeleton", "the **难度等级** line must end with two spaces")
    for i in range(1, len(SKELETON)):
        if i not in order:
            err(path, None, "skeleton", f"missing '## {SKELETON[i]}'")
    if 2 in order and not steps:
        err(path, None, "skeleton", "'## 实践练习' has no '#### 逐步解析 (Step-by-Step Solution)'")
    if 2 in order and not difficulty:
        err(path, None, "skeleton", "'## 实践练习' has no '**难度等级**' line")
    # The last block must be the Key Takeaway blockquote.
    lines = text.rstrip().split("\n")
    i = len(lines) - 1
    while i >= 0 and lines[i].startswith(">") and not lines[i].startswith(TAKEAWAY):
        i -= 1
    if i < 0 or not lines[i].startswith(TAKEAWAY):
        err(path, len(lines), "skeleton", f"the article must end with the '{TAKEAWAY}' blockquote")
    elif not lines[i].endswith("  "):
        err(path, i + 1, "skeleton", "the Key Takeaway's first line must end with two spaces")


def takeaway_paragraph(text: str) -> tuple[int, str] | None:
    """(line_no, text) of the Key Takeaway's first paragraph, after its label."""
    lines = text.split("\n")
    for i, line in enumerate(lines):
        if line.startswith(TAKEAWAY):
            para = [line[len(TAKEAWAY):]]
            for nxt in lines[i + 1:]:
                if not nxt.startswith(">") or not nxt[1:].strip():
                    break
                para.append(nxt[1:])
            return i + 1, " ".join(p.strip() for p in para).strip()
    return None


def must_line_up(line: str, i: int) -> bool:
    """Is line[i] a diagram character that has to line up with other lines?"""
    c = line[i]
    if "─" <= c <= "╿":
        return c not in HORIZONTAL
    if c in VERTICAL_ARROWS:
        return True
    if c == "|":  # but not the norm bars of ||x||
        return "|" not in (line[i - 1:i], line[i + 1:i + 2])
    if c == "+":  # a box corner or edge, not a sign or a sum
        return any(n in "-=|+_" or "─" <= n <= "╿" for n in (line[i - 1:i], line[i + 1:i + 2]) if n)
    if c == "^":  # an axis arrow, not a power such as W^T
        return i == 0 or not (line[i - 1].isalnum() or line[i - 1] in ")]}_")
    return False


def check_diagrams(path: Path, text: str) -> None:
    fix = "it is shifted (CJK is double width); move the Chinese to the end of the line or below"
    for no, line in diagram_lines(text):
        wide = next((i for i, c in enumerate(line) if unicodedata.east_asian_width(c) in "WF"), None)
        if wide is None:
            continue
        bad = next((i for i in range(wide + 1, len(line)) if must_line_up(line, i)), None)
        if bad is not None:
            err(path, no, "diagram", f"'{line[bad]}' follows Chinese text on this line, so {fix}")
        elif m := re.search(r"\S {3,}(\S)", line[wide:]):
            err(path, no, "diagram", f"a column ('{m.group(1)}…' after a gap) follows Chinese text "
                f"on this line, so {fix}")


def check_readme_budget(path: Path, text: str) -> None:
    """Root README: each article bullet is one short line."""
    article_link = re.compile(
        r"\]\(\./(?:chapter-\d\d-[^/)]+/\d\d-[^)]+|ai-primers/(?!README|GLOSSARY)[^)]+)\.md\)")
    lines = text.split("\n")
    for i, line in enumerate(lines):
        m = article_link.search(line) if re.match(r"[*-]\s", line) else None
        if not m:
            continue
        summary = re.sub(r"^[*\s:：—–-]+", "", line[m.end():])
        if (n := visible_len(summary)) > README_BULLET_MAX:
            err(path, i + 1, "budget", f"{n} characters after the link (max {README_BULLET_MAX})")
        nxt = lines[i + 1] if i + 1 < len(lines) else ""
        if nxt.strip() and not re.match(r"[*-]\s|#", nxt):
            err(path, i + 1, "budget", "article bullet continues on the next line; keep it to one line")


# ---------------------------------------------------------------- --refs mode

if sys.argv[1:2] == ["--refs"]:
    targets: list[Path] = []
    for arg in sys.argv[2:]:
        p = Path(arg).resolve()
        targets += sorted(p.rglob("*.md")) if p.is_dir() else [p]
    report_refs(targets or md_files)
    sys.exit(0)
elif sys.argv[1:]:
    sys.exit(__doc__.split("\n\n")[1])

# ---------------------------------------------------------------- run per-file checks

for path in md_files:
    text = path.read_text(encoding="utf-8")
    rel = path.relative_to(ROOT).as_posix()
    is_article = is_problem(path)
    defs = {m.group(1).lower() for _, l in prose_lines(text) if (m := REF_DEF.match(l))}
    check_tables(path, list(prose_lines(text)))
    check_refs(path, text)
    check_diagrams(path, text)
    if is_article:
        check_skeleton(path, text)
    if is_article or path in primer_articles:
        if len(text.encode("utf-8")) > ARTICLE_MAX_BYTES:
            warn(path, None, "budget", f"{len(text.encode('utf-8')):,} bytes (aim for at most {ARTICLE_MAX_BYTES:,})")
        if (para := takeaway_paragraph(text)) and (n := visible_len(para[1])) > TAKEAWAY_MAX:
            warn(path, para[0], "budget", f"Key Takeaway first paragraph has {n} characters "
                 f"(aim for at most {TAKEAWAY_MAX})")
    chapter_words = None
    if is_article:
        chapter_words = CHAPTER1_WORDS_RE if path.parent.name.startswith("chapter-01-") else CHAPTER_WORDS_RE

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
        # wordings to avoid
        if rel != "AGENTS.md":
            stripped = line
            for phrase in TERMS_ALLOWED.get(rel, []):
                stripped = stripped.replace(phrase, "")
            for pattern, fix in TERMS.items():
                if m := re.search(pattern, stripped):
                    err(path, no, "terms", f"'{m.group(0)}': {fix}")
        # chapter words where a single problem is meant
        if chapter_words:
            for word in dict.fromkeys(chapter_words.findall(line)):
                fix = CHAPTER_WORDS.get(word, "本题 / 本文")
                where = "chapter 1 articles" if word == "本章" else "a Problem article"
                err(path, no, "chapter-words", f"'{word}' in {where}: write {fix}")


# ---------------------------------------------------------------- index checks

root_readme = (ROOT / "README.md").read_text(encoding="utf-8")
root_glossary = (ROOT / "GLOSSARY.md").read_text(encoding="utf-8")
primer_readme = (ROOT / "ai-primers" / "README.md").read_text(encoding="utf-8")
check_readme_budget(ROOT / "README.md", root_readme)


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
if warnings:
    print("\nwarnings (not counted):")
    for w in warnings:
        print(w)
print(f"\nchecked {len(md_files)} files ({len(articles)} problems, {len(primers)} primers): "
      f"{len(errors)} problem(s), {len(warnings)} warning(s)")
sys.exit(1 if errors else 0)
