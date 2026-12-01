#!/usr/bin/env python3
"""Numeric checks: the verify/p*.py scripts and the Python code in the articles.

Usage:  uv run --with numpy python -I scripts/verify.py [PATH ...]
        (the system Python has no NumPy; exit code 1 if anything fails)

  scripts   every verify/p*.py runs in a subprocess with the same interpreter and -I
            and must exit 0 (each is a standalone NumPy-only script that asserts and
            prints "pNN ok")
  code      the ```python blocks of each .md file run in order, in one namespace per
            file; an exception is a failure. A block whose first line is
            "# verify: skip", or whose fence follows a "<!-- verify: skip -->" line
            (invisible to readers), is not run. Blocks may import numpy, math, itertools,
            functools and collections; in a block that also imports anything else
            (torch, ...), the top-level statements that use such a module, or a name
            computed from one, are skipped ("partly run") and the rest still runs.
  outputs   what the article says the code prints must match what it prints:
            * a one-line top-level print(...) with a "# expected" comment. The
              expected part ends at the first "，", "：", "（", ";", "←", two spaces,
              CJK character or "(" + CJK outside brackets, and continues on the next
              comment-only lines while a bracket is open. Comments that start with
              "≈" or have no number, True/False/nan or bracket are not checked. The
              text of print's string arguments (labels) is ignored, and the expected
              values may be part of the printed ones.
            * a fully run block's whole output, listed either in a ```text block right
              after it (optionally after a label such as "运行输出："), or in the
              comment-only lines that end the block when there are as many of them as
              printed lines; compared line by line.
            Numbers, True/False/nan and brackets are compared, numbers to the
            precision written in the article.

With PATH arguments (verify/pNN.py scripts and/or .md files), only those are run.
Output: one line per Problem (or other file with code), failures indented below it,
then a summary.
"""
from __future__ import annotations

import ast
import contextlib
import io
import re
import subprocess
import sys
import textwrap
import unicodedata
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ALLOWED_MODULES = {"numpy", "math", "itertools", "functools", "collections"}
SKIP_MARK = "# verify: skip"
SKIP_COMMENT = "<!-- verify: skip -->"  # invisible marker on the line before the fence
CUT = set("，：（;←")
TOKEN = re.compile(r"(?<![\w.])[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?(?![\w.])"
                   r"|\b(?:True|False|nan|inf|None)\b|[\[\]()]")
OUTPUT_LEAD = re.compile(r"(输出|运行结果|[Oo]utput)(结果)?(如下)?\s*[:：]$")  # e.g. 运行输出：


def rel(path: Path) -> str:
    return path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else str(path)


def wide(c: str) -> bool:
    return unicodedata.east_asian_width(c) in "WF"


def short(text: str, n: int = 70) -> str:
    text = " ".join(text.split())
    return text if len(text) <= n else text[:n - 3] + "..."


# ---------------------------------------------------------------- verify scripts

def run_script(path: Path) -> list[str]:
    """Failures of one verify script (empty if it exits 0)."""
    try:
        r = subprocess.run([sys.executable, "-I", str(path)], capture_output=True,
                           text=True, timeout=600, cwd=ROOT)
    except subprocess.TimeoutExpired:
        return [f"{rel(path)}: timed out"]
    if r.returncode == 0:
        return []
    lines = [l.strip() for l in (r.stderr or r.stdout).splitlines()
             if l.strip() and not re.fullmatch(r"[\s^~]+", l)] or [f"exit code {r.returncode}"]
    where = re.findall(rf'File "{re.escape(str(path))}", line (\d+)', r.stderr)
    msg = lines[-1]
    if re.fullmatch(r"\w*(Error|Exception)", msg) and len(lines) > 1:
        msg += f" at: {lines[-2]}"  # e.g. a bare AssertionError: show the assert
    return [f"{rel(path)}{':' + where[-1] if where else ''}: {msg}"]


# ---------------------------------------------------------------- comparing printed values

def number_matches(expected: str, actual: str) -> bool:
    e, a = float(expected), float(actual)
    if e != e or a != a:  # nan
        return e != e and a != a
    m = re.match(r"[-+]?\d*(?:\.(\d*))?(?:[eE]([-+]?\d+))?$", expected)
    decimals, exp = len(m.group(1) or ""), int(m.group(2) or 0)
    tol = 0.5 * 10.0 ** (exp - decimals) if decimals else 0.0
    return abs(e - a) <= tol * (1 + 1e-9) + 1e-12 * abs(e)


def is_number(token: str) -> bool:
    return token[0] in "+-.0123456789"


def tokens_equal(expected: list[str], actual: list[str]) -> bool:
    return len(expected) == len(actual) and all(
        (is_number(e) and is_number(a) and number_matches(e, a)) if is_number(e) else e == a
        for e, a in zip(expected, actual))


def tokens_within(expected: list[str], actual: list[str]) -> bool:
    n = len(expected)
    return any(tokens_equal(expected, actual[i:i + n]) for i in range(len(actual) - n + 1))


def expected_text(comment: str, following: list[str]) -> str | None:
    """The value part of a '# expected' comment (see the docstring)."""
    s = comment.lstrip("#").strip()
    if s.startswith("≈"):
        return None
    out, depth, i, more = [], 0, 0, iter(following)
    while True:
        if i == len(s):
            nxt = next(more, None) if depth else None
            if nxt is None or not nxt.strip().startswith("#"):
                break
            s += " " + nxt.strip().lstrip("#").strip()
            continue
        c = s[i]
        if depth == 0 and (c in CUT or s.startswith("  ", i) or wide(c)
                           or (c == "(" and i + 1 < len(s) and wide(s[i + 1]))):
            break
        depth = depth + 1 if c in "[(" else max(0, depth - 1) if c in "])" else depth
        out.append(c)
        i += 1
    return "".join(out).strip()


def strip_labels(call: ast.Call, printed: str) -> str:
    """Drop the text of print's string arguments (labels such as "rank(C):")."""
    labels = []
    for arg in call.args:
        if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
            labels.append(arg.value)
        elif isinstance(arg, ast.JoinedStr):
            labels += [v.value for v in arg.values if isinstance(v, ast.Constant)]
    pos = 0
    for label in labels:
        k = printed.find(label, pos) if label.strip() else -1
        if k >= 0:
            printed = printed[:k] + " " + printed[k + len(label):]
            pos = k + 1
    return printed


# ---------------------------------------------------------------- running code blocks

class Block:
    def __init__(self, first: int, lines: list[str]):
        self.first = first  # line number of the first code line
        self.src = textwrap.dedent("\n".join(lines))
        self.listing: list[tuple[int, str]] = []  # (line_no, text) of the claimed output
        self.listing_is_block = False  # from a ```text block, not trailing comments
        self.skip = False


def python_blocks(text: str) -> list[Block]:
    """The ```python blocks, each with the output listing that follows it, if any."""
    lines, blocks, i = text.split("\n"), [], 0
    while i < len(lines):
        if lines[i].strip() != "```python":
            i += 1
            continue
        j = i + 1
        while j < len(lines) and not lines[j].strip().startswith("```"):
            j += 1
        block = Block(i + 2, lines[i + 1:j])
        block.skip = i > 0 and lines[i - 1].strip() == SKIP_COMMENT
        k = j + 1  # look for a ```text block right after it
        while k < len(lines) and not lines[k].strip():
            k += 1
        if k < len(lines) and OUTPUT_LEAD.search(lines[k].strip()):
            k += 1
            while k < len(lines) and not lines[k].strip():
                k += 1
        if k < len(lines) and lines[k].strip() == "```text":
            end = k + 1
            while end < len(lines) and not lines[end].strip().startswith("```"):
                end += 1
            block.listing = [(n + 1, lines[n]) for n in range(k + 1, end)]
            block.listing_is_block = True
        else:  # trailing comment-only lines
            n = j
            while n > i + 1 and lines[n - 1].strip().startswith("#"):
                n -= 1
            block.listing = [(m + 1, lines[m].strip()[1:]) for m in range(n, j)]
        blocks.append(block)
        i = j + 1
    return blocks


def other_imports(stmt: ast.stmt) -> bool:
    if isinstance(stmt, ast.Import):
        return any(a.name.split(".")[0] not in ALLOWED_MODULES for a in stmt.names)
    if isinstance(stmt, ast.ImportFrom):
        return stmt.level > 0 or (stmt.module or "").split(".")[0] not in ALLOWED_MODULES
    return False


def names(stmt: ast.stmt) -> tuple[set[str], set[str]]:
    """(names the statement reads, names it binds at top level)."""
    used = {n.id for n in ast.walk(stmt) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
    if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        bound = {stmt.name}
    elif isinstance(stmt, (ast.Import, ast.ImportFrom)):
        bound = {(a.asname or a.name).split(".")[0] for a in stmt.names}
    else:
        bound = {n.id for n in ast.walk(stmt)
                 if isinstance(n, ast.Name) and isinstance(n.ctx, (ast.Store, ast.Del))}
    return used, bound


class CodeResult:
    def __init__(self):
        self.blocks = self.partial = self.skipped = self.outputs = 0
        self.failures: list[str] = []


def check_print(path: Path, no: int, stmt: ast.stmt, src_lines: list[str],
                printed: str, res: CodeResult) -> None:
    """Compare a one-line print(...) with its '# expected' comment."""
    call = stmt.value if isinstance(stmt, ast.Expr) else None
    if not (isinstance(call, ast.Call) and isinstance(call.func, ast.Name)
            and call.func.id == "print" and stmt.lineno == stmt.end_lineno):
        return
    comment = src_lines[stmt.lineno - 1].encode()[stmt.end_col_offset:].decode().strip()
    if not comment.startswith("#"):
        return
    expected = expected_text(comment, src_lines[stmt.lineno:])
    want = TOKEN.findall(expected or "")
    if not want:
        return
    res.outputs += 1
    if not tokens_within(want, TOKEN.findall(strip_labels(call, printed))):
        res.failures.append(f"{rel(path)}:{no}: comment says {expected!r}, printed {short(printed)!r}")


def check_listing(path: Path, block: Block, printed: str, res: CodeResult) -> None:
    """Compare a block's whole output with the listing after it or in its last comments."""
    claimed = [(no, text) for no, text in block.listing if text.strip()]
    lines = [l for l in printed.split("\n") if l.strip()]
    if not claimed or not lines or (len(claimed) != len(lines) and not block.listing_is_block):
        return  # trailing comments that are not a listing of the output
    if len(claimed) != len(lines):
        res.failures.append(f"{rel(path)}:{claimed[0][0]}: the output listing has "
                            f"{len(claimed)} lines, the code prints {len(lines)}")
        return
    for (no, text), line in zip(claimed, lines):
        res.outputs += 1
        if not tokens_equal(TOKEN.findall(text), TOKEN.findall(line)):
            res.failures.append(f"{rel(path)}:{no}: listed {short(text.strip())!r}, "
                                f"printed {short(line)!r}")


def run_code(path: Path) -> CodeResult | None:
    """Run the ```python blocks of one .md file; None if it has none."""
    blocks = python_blocks(path.read_text(encoding="utf-8"))
    if not blocks:
        return None
    res, ns, unavailable = CodeResult(), {"__name__": "__main__"}, set()
    for block in blocks:
        res.blocks += 1
        if block.skip or block.src.lstrip().startswith(SKIP_MARK):
            res.skipped += 1
            continue
        try:
            tree = ast.parse(block.src)
        except SyntaxError as e:
            res.failures.append(f"{rel(path)}:{block.first + (e.lineno or 1) - 1}: SyntaxError: {e.msg}")
            continue
        src_lines, partial, crashed, output = block.src.split("\n"), False, False, []
        for stmt in tree.body:
            no = block.first + stmt.lineno - 1
            used, bound = names(stmt)
            if other_imports(stmt) or used & unavailable:
                unavailable |= bound
                partial = True
                continue
            buf = io.StringIO()
            try:
                code = compile(ast.Module(body=[stmt], type_ignores=[]), f"{rel(path)}:{no}", "exec")
                with contextlib.redirect_stdout(buf), warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    exec(code, ns)
            except Exception as e:  # noqa: BLE001 - every exception is a finding
                hint = " (a fragment? put '<!-- verify: skip -->' on the line before the fence)" * isinstance(e, NameError)
                res.failures.append(f"{rel(path)}:{no}: {type(e).__name__}: {e}{hint}")
                unavailable |= bound | ({e.name} if isinstance(e, NameError) else set())
                crashed = True
                continue
            finally:
                output.append(buf.getvalue())
            check_print(path, no, stmt, src_lines, buf.getvalue(), res)
        res.partial += partial
        if not partial and not crashed:
            check_listing(path, block, "".join(output), res)
    return res


# ---------------------------------------------------------------- main

def problem_number(path: Path) -> int | None:
    if path.suffix == ".py":
        m = re.match(r"p(\d+)", path.name)
    else:
        m = re.match(r"(\d\d)-", path.name) if path.parent.name.startswith("chapter-") else None
    return int(m.group(1)) if m else None


def plural(n: int, word: str) -> str:
    return f"{n} {word}{'s' * (n != 1)}"


def main() -> int:
    try:
        import numpy  # noqa: F401
    except ImportError:
        print("NumPy is missing: run  uv run --with numpy python -I scripts/verify.py")
        return 2
    paths = [Path(a).resolve() for a in sys.argv[1:]]
    scripts = [p for p in paths if p.suffix == ".py"] if paths else sorted(
        (ROOT / "verify").glob("p*.py"), key=lambda p: (problem_number(p) or 0, p.name))
    md_files = [p for p in paths if p.suffix == ".md"] if paths else sorted(
        p for p in ROOT.rglob("*.md") if not any(part.startswith(".") for part in p.parts))

    units: dict[object, dict] = {}  # Problem number or file -> {"script", "code", "failures"}

    def unit(path: Path) -> dict:
        key = problem_number(path) or rel(path)
        return units.setdefault(key, {"script": None, "code": None, "failures": []})

    if not paths:  # list every Problem article, also those with nothing to run
        for p in md_files:
            if problem_number(p):
                unit(p)
    failed_scripts = 0
    for p in scripts:
        fails = run_script(p)
        u = unit(p)
        u["script"] = "FAIL" if fails else "ok"
        u["failures"] += fails
        failed_scripts += bool(fails)
    total = CodeResult()
    for p in md_files:
        res = run_code(p)
        if res is None:
            continue
        detail = plural(res.blocks, "block")
        if res.partial:
            detail += f", {res.partial} partly run"
        if res.skipped:
            detail += f", {res.skipped} skipped"
        u = unit(p)
        u["code"] = f"{'FAIL' if res.failures else 'ok'} ({detail}; {plural(res.outputs, 'output')} checked)"
        u["failures"] += res.failures
        for attr in ("blocks", "partial", "skipped", "outputs"):
            setattr(total, attr, getattr(total, attr) + getattr(res, attr))
        total.failures += res.failures

    for key in sorted(units, key=lambda k: (0, k, "") if isinstance(k, int) else (1, 0, k)):
        u = units[key]
        if isinstance(key, int):
            print(f"P{key:<4} script {u['script'] or '-':<4}  code {u['code'] or '-'}")
        else:
            print(f"{key}  code {u['code'] or '-'}")
        for f in u["failures"]:
            print(f"      {f}")
    print(f"\nscripts: {len(scripts)} run, {failed_scripts} failed · code: "
          f"{plural(total.blocks, 'block')} ({total.partial} partly run, {total.skipped} skipped), "
          f"{plural(total.outputs, 'output')} checked, {len(total.failures)} failed")
    return 1 if failed_scripts or total.failures else 0


if __name__ == "__main__":
    sys.exit(main())
