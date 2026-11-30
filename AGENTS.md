# AGENTS.md

Guidelines for authoring and reviewing math-for-AI articles in this repository.

## Repository Conventions

- **File naming**: `NN-kebab-case-english-topic.md` (`09-...`, `10-...`), matching the problem number `Problem N`. Articles live in the directory of their chapter, named `chapter-NN-kebab-case-topic/` (e.g. `chapter-01-vector-foundations/`); only cross-chapter files (`README.md`, `GLOSSARY.md`, `AGENTS.md`, `SOURCE-ERRATA.md`) stay at the repo root, and tooling lives in `scripts/`.
- **Glossaries**: Each chapter directory and `ai-primers/` has its own `GLOSSARY.md`; the root `GLOSSARY.md` is only an index plus the translation conventions. A term appears in exactly one glossary, the one for the chapter of its earliest source (e.g. 点积 was first introduced in Problem 7, so it lives in chapter 1 and also cites Problem 16). Terms cited only by AI primers go in `ai-primers/GLOSSARY.md`. Each definition is at most two sentences and 100 characters, not counting math or inline code; derivations, examples and caveats belong in the articles.
- **Numbering**: Problem numbers run continuously across chapters (chapter 2 starts at Problem 16). Problems may arrive out of order; the file number is always the problem number, not the arrival order.
- **AI primers**: Background explainers for AI concepts that the math articles mention but do not develop (e.g. CNN architecture) live in `ai-primers/`, separate from the chapter directories. They are not numbered as `Problem N`, use plain kebab-case names (e.g. `convolutional-neural-networks.md`), and are listed in `ai-primers/README.md` and the root README's "AI 背景知识" section. They keep the bilingual style, Notation section, worked example with explicit steps, and closing Key Takeaway, but are not bound to the `Problem N` exercise template.
- **No derived counters**: Do not write problem ranges or counts that must change when an article is added, including guesses about unfinished chapters (e.g. "已加入 Problem 16–19", "第 3 章 (P31–P45)"); point to the index tables instead. A finished chapter may state its final count.

## Adding a Problem (Checklist)

1. **Recompute** every value in the source problem and check its claims (see "Source problems and errata"). Use `uv run --with numpy python -I <script>.py` with the script in a scratch directory outside the repo; the system Python has no NumPy.
2. **Write** `chapter-NN-.../NN-slug.md` following the skeleton below. If the paste opens a new chapter, do "Starting a chapter" first.
3. **Chapter README**: add a row to the `Problem 索引` table; if the article builds on earlier chapters, update the 衔接 bullets (see the chapter README skeleton).
4. **Root README**: add a bullet with a relative link (including the chapter directory) and a one-line summary under the right module of the chapter, creating a new `### k.` module if none fits.
5. **Glossaries**: in the chapter glossary, add new terms to the matching topic section, symbols to 符号速查, confusing pairs to 易混淆概念对照, and English-only terms to 保留英文的术语. For a term that already exists in this or an earlier chapter's glossary (grep for it), append `[PN][pN]` to its 出处 there instead of adding a row, if the article explains or applies the term rather than just mentioning it. Every glossary that cites `[PN]` defines it at the bottom: `[pN]: ./NN-slug.md` in the article's own chapter, `[pN]: ../chapter-NN-.../NN-slug.md` elsewhere.
6. **SOURCE-ERRATA.md**: if the source has any error or imprecision, add a `## Problem N：中文标题` section with a link to the article and a `原题位置 | 原题内容 | 问题与正确内容 | 文章中的对应位置` table; bare references such as `AI 拓展 §2` in the last column mean that article. Errors in a chapter intro go in the section of the problem it arrived with (原题位置 `章节引言`); errors in a chapter summary go in a `## Chapter N 总结` section after the chapter's last problem. A blank Diagram section in the paste is usually an image lost in copying, not a source error: draw your own diagram and do not log it.
7. **Back-links**: if the article corrects or deepens a statement in an earlier article, fix or link it there.
8. **Run** `python3 scripts/check.py` until it reports 0 problems, then review what it does not check (see "Tooling").

**Reading efficiently**: before writing, read this file plus one reference article ([Problem 17](chapter-02-dot-product/17-interpret-dot-product-as-similarity.md) or [Problem 19](chapter-02-dot-product/19-zero-dot-product-orthogonal-inputs.md)). For other articles you cite, get the outline with `grep -n '^#' <file>` and read only the sections you need. To find where a term is defined, grep the chapter glossaries (`grep -n '术语名' */GLOSSARY.md`) instead of reading them in full.

## Chapters

**Starting a chapter**: a paste that begins with a chapter header (`CHAPTER N: ...` followed by an intro and a key rule) opens a new chapter. The intro and key rule are source text too: check them like a problem, then adapt them for the chapter README.

1. Create `chapter-NN-topic/README.md` (skeleton below) and `chapter-NN-topic/GLOSSARY.md` with the previous chapter's layout: intro linking the earlier glossaries, table of contents, 符号速查, topic sections, 易混淆概念对照, 保留英文的术语, and `[pN]` definitions at the bottom.
2. Add a `## 第 N 章：中文 (Chapter N: English)` section to the root README, before "AI 背景知识", and a row to the index table in the root `GLOSSARY.md`.
3. Turn the previous chapter README's mention of the next chapter into a link to the new README.

**Finishing a chapter**: after its last problem, fill 本章小结 and 知识图谱与学习路径 in the chapter README, drop the in-progress notes there and in the root README, and check the source's chapter summary, if any (checklist item 6).

Chapter README skeleton (chapter 2 is the reference):

```markdown
# 第 N 章：中文 (Chapter N: English)

Intro paragraph; while the chapter is incomplete, a "> **状态**：..." note.
**核心公式 (Key Formula)** or **核心规则 (Key Rule)**: display equation
Links: chapter GLOSSARY.md, root GLOSSARY.md, root README, previous chapter

## 与前 N 章的衔接 (Where Earlier Chapters Already Used It)
* one bullet per topic: earlier Problem + section that used it → the Problem here that develops it
## 本章小结 (Chapter Summary)        table: # | 要点 | 核心结论（含工程边界） | 对应 Problem
## 知识图谱与学习路径 (Knowledge Graph & Learning Path)    Mermaid flowchart + ### 建议学习路径
## Problem 索引 (Problem Index)      table: Problem | 主题 | 难度
```

## Article Structure

Problems 16 onward follow this skeleton (most of chapter 1 uses a subset):

```markdown
# 中文标题 (English Title)

Intro: 1–3 paragraphs linking earlier Problems to the AI motivation.

---

## 核心概念入门 (Conceptual Bridge)
### 1. ...                     numbered; prerequisites, derivations, intuition

---

## 数学符号说明 (Notation)
- **名称 (English Name)**: symbol and definition（[Problem N](...) where it comes from）

---

## 实践练习 (Problem N)
### 练习标题 (English Title)
**难度等级**: Beginner (初学者)
**核心概念**: 中文 (English)
#### 问题描述 (Problem Statement)
#### 给定数值 (Given Values)
#### 题意解读 (Reading the Problem)     optional table: 题目中的说法 | 数学上在问什么 | 要做的事
#### xx示意图 (xx Diagram)              optional ASCII diagram in a ```text block

---

#### 逐步解析 (Step-by-Step Solution)
**Step 1: ...**                        explicit intermediate calculations
**Step k（补充）: ...**                 optional extensions beyond the problem statement

---

## AI 工程深入与拓展 (Engineering Insights & Deep Dive)
### 1. ...                     numbered; AI/ML meaning of the math
### k. 代码实现与数值细节        usually present
### k. 常见误区 (Common Pitfalls)
### k. 术语加油站 (Terminology Glossary)

---

> **核心要点 (Key Takeaway)**:
> **Bold sentence: the problem's conclusion with its key numbers.**
>
> Second paragraph: the practical ML/DL meaning, with its limits.
```

- **核心概念入门** is required whenever the article uses math not developed in earlier Problems (e.g. coordinate systems, the exponential function): explain it before the notation and exercise instead of assuming prior knowledge.
- Keep the two-space line breaks after `**难度等级**` and the first line of the Key Takeaway, as in the existing articles.

## Writing & Technical Rigor

- **Bilingual terminology**: Write prose in Simplified Chinese; include English terms in parentheses on first mention (e.g., `特征空间 (Feature Space)`) and bilingual headings.
- **Keep English when there is no good Chinese**: Do not force a literal translation of an English term or idiom (e.g. *building blocks* is not "积木"). Keep established terms such as logit, token, Softmax, ReLU, Query/Key in English, explain them in plain Chinese, and list new ones in the 保留英文的术语 section of the chapter glossary.
- **LaTeX formatting**: Use `$...$` for inline math and `$$...$$` for display equations; format vectors and matrices in bold (`\mathbf{x}`, `\mathbf{W}`). Inside a table a bare `|` ends the cell: write norms as `\lVert\mathbf{x}\rVert` and absolute values as `\lvert x\rvert`.
- **ASCII diagrams**: CJK characters are double-width and shift everything after them, so on a diagram line nothing that must line up with other lines (box edges, axis marks, bracket ends, column labels) may follow Chinese text. Put Chinese labels at the end of a line, one per line, or in a list below the diagram. Check that columns line up, e.g. by printing the character index of each column: nothing else checks diagrams.
- **Cross-references**: Cite earlier articles as `[Problem N](relative/path.md)`, and their sections as `Problem N AI 拓展 §k`, `Problem N 概念入门 §k` or `Problem N Step k`. A reference without `Problem N` before it (as text, or as a `[Problem N](...)` or `[PN](...)` link) means the current article, so repeat it for every reference to another article, even mid-sentence; outside articles and AI primers, `scripts/check.py` rejects such bare references. Update references when renumbering sections.
- **Technical accuracy checks** before finalizing any article:
  - Verify real-world ML examples (e.g., embedding similarity reflects semantic co-occurrence, not spelling).
  - Distinguish **column-wise feature scaling** (Z-score / Min-Max for heterogeneous feature scales) from **sample-wise L2 normalization** (unit-length projection) and **L2 weight decay** (regularization against overfitting).
  - State the exact role of architectural mechanisms (e.g., $1/\sqrt{d_k}$ prevents dot-product variance growth / Softmax saturation; LayerNorm or QK-Norm controls vector magnitudes).
  - Note domain/quadrant constraints on formulas (e.g., $\arctan(y/x)$ assumes $x > 0$; use `atan2(y, x)` for general quadrants).
- **Source problems and errata**: Each `Problem N` is adapted from an external English exercise that readers never see, and the pasted source often contains errors. Articles present only the correct content: never quote the source, refer to it ("原文" / "原解答"), or point out its mistakes; a mistake that readers commonly make may still be taught as a general pitfall. A `#### 题意解读 (Reading the Problem)` table, if present, interprets the article's own problem statement. Log every error or imprecision in [SOURCE-ERRATA.md](SOURCE-ERRATA.md) (checklist item 6).

## Tooling

- `python3 scripts/check.py` (standard library only; its docstring lists every check) verifies links and anchors, cross-references, `$` balance, tables, glossary limits and placement, and index sync, and exits with code 1 if anything is wrong. Ordinary uses of words like 原题 that are unrelated to the source go in its `SOURCE_ALLOWED` list.
- It does not check computed values and claims, ASCII diagram alignment, derived counters, or whether existing glossary terms that a new article explains cite it.

## Commits

Commit only when asked, directly on `main`, after `scripts/check.py` passes: one commit per batch of work, with a subject `docs: <imperative summary>` and a short prose body on what changed and why. Push only when asked.
