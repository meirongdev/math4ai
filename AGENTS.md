# AGENTS.md

Guidelines for authoring and reviewing math-for-AI articles in this repository.

## Repository Conventions

- **File naming**: `NN-kebab-case-english-topic.md` (`09-...`, `10-...`), matching the problem number `Problem N`. Articles live in the directory of their chapter, named `chapter-NN-kebab-case-topic/` (e.g. `chapter-01-vector-foundations/`); only cross-chapter files (`README.md`, `GLOSSARY.md`, `AGENTS.md`, `SOURCE-ERRATA.md`) stay at the repo root, and tooling lives in `scripts/`.
- **Glossaries**: Each chapter directory and `ai-primers/` has its own `GLOSSARY.md`; the root `GLOSSARY.md` is only an index plus the translation conventions. A term appears in exactly one glossary, the one for the chapter of its earliest source (e.g. 点积 was first introduced in Problem 7, so it lives in chapter 1 and also cites Problem 16). Terms cited only by AI primers go in `ai-primers/GLOSSARY.md`. Each definition is at most two sentences and 100 characters, not counting math; derivations, examples and caveats belong in the articles.
- **Numbering**: Problem numbers run continuously across chapters (chapter 2 starts at Problem 16). Problems may arrive out of order; the file number is always the problem number, not the arrival order.
- **AI primers**: Background explainers for AI concepts that the math articles mention but do not develop (e.g. CNN architecture) live in `ai-primers/`, separate from the chapter directories. They are not numbered as `Problem N`, use plain kebab-case names (e.g. `convolutional-neural-networks.md`), and are listed in `ai-primers/README.md` and the root README's "AI 背景知识" section. They keep the bilingual style, Notation section, worked example with explicit steps, and closing Key Takeaway, but are not bound to the `Problem N` exercise template.
- **No derived counters**: Do not write problem ranges or counts that must be bumped for every new article (e.g. "已加入 Problem 16–19"); point to the index tables instead.

## Adding a Problem (Checklist)

1. **Recompute** every value in the source problem and check its claims (see "Source problems and errata"). Use `uv run --with numpy python -I <script>.py` with the script in a scratch directory outside the repo; the system Python has no NumPy.
2. **Write** `chapter-NN-.../NN-slug.md` following the skeleton below.
3. **Chapter README**: add a row to the `Problem 索引` table; if the article builds on earlier chapters, update the chapter README's 衔接 bullets ("与第 1 章的衔接" in chapter 2, "与前两章的衔接" in chapter 3).
4. **Root README**: add a bullet with a relative link (including the chapter directory) and a one-line summary under the right module of the chapter, creating a new `### k.` module if none fits. When a chapter is added, create its `chapter-NN-.../README.md` and a chapter section in the root README.
5. **Chapter glossary** (`chapter-NN-.../GLOSSARY.md`): add new terms to the matching topic section, symbols to 符号速查, confusing pairs to 易混淆概念对照, and English-only terms to 保留英文的术语. For a term that already exists in this or an earlier chapter's glossary (grep for it), append `[PN][pN]` to its 出处 there instead of adding a row. Add the `[pN]: ./NN-slug.md` definition at the bottom of the chapter glossary, plus one in any other glossary where you appended a citation.
6. **SOURCE-ERRATA.md**: add a `## Problem N` section if the source has any error or imprecision.
7. **Back-links**: if the article corrects or deepens a statement in an earlier article, fix or link it there.
8. **Run** `python3 scripts/check.py` and fix everything it reports.

**Reading efficiently**: before writing, read this file plus one reference article ([Problem 17](chapter-02-dot-product/17-interpret-dot-product-as-similarity.md) or [Problem 19](chapter-02-dot-product/19-zero-dot-product-orthogonal-inputs.md)). For other articles you cite, get the outline with `grep -n '^#' <file>` and read only the sections you need. To find where a term is defined, grep the chapter glossaries (`grep -n '术语名' */GLOSSARY.md`) instead of reading them in full.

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
- **LaTeX formatting**: Use `$...$` for inline math and `$$...$$` for display equations; format vectors in bold (`\mathbf{x}`, `\mathbf{w}`). Inside tables write norms as `\lVert\mathbf{x}\rVert`, because `\|` breaks the table.
- **ASCII diagrams**: Put Chinese text only at the end of a diagram line; CJK characters are double-width and shift everything after them.
- **Cross-references**: Cite earlier articles as `[Problem N](relative/path.md)`, and their sections as `Problem N AI 拓展 §k`, `Problem N 概念入门 §k` or `Problem N Step k` (without `Problem N`, the reference is to the current article). `scripts/check.py` verifies that these sections exist, so update references when renumbering sections.
- **Technical accuracy checks** before finalizing any article:
  - Verify real-world ML examples (e.g., embedding similarity reflects semantic co-occurrence, not spelling).
  - Distinguish **column-wise feature scaling** (Z-score / Min-Max for heterogeneous feature scales) from **sample-wise L2 normalization** (unit-length projection) and **L2 weight decay** (regularization against overfitting).
  - State the exact role of architectural mechanisms (e.g., $1/\sqrt{d_k}$ prevents dot-product variance growth / Softmax saturation; LayerNorm or QK-Norm controls vector magnitudes).
  - Note domain/quadrant constraints on formulas (e.g., $\arctan(y/x)$ assumes $x > 0$; use `atan2(y, x)` for general quadrants).
- **Source problems and errata**: Each `Problem N` is adapted from an external English exercise that readers never see. Recompute every value in the source and check its claims before writing. Articles present only the correct content: never quote the source, refer to it ("原文" / "原解答"), or point out its mistakes. A `#### 题意解读 (Reading the Problem)` table, if present, interprets the article's own problem statement (`题目中的说法 | 数学上在问什么 | 要做的事`). Record every error or imprecision found in the source in [SOURCE-ERRATA.md](SOURCE-ERRATA.md) under that problem, with the location of the correct content in the article. A mistake that readers commonly make may still be taught in the article as a general pitfall.

## Tooling

- `python3 scripts/check.py` (standard library only) checks relative links and anchors, reference-style link labels, section/step cross-references, mentions of the source problem in articles, `$` balance per line, table cell counts and stray `\|` in tables, glossary definition length (two sentences, 100 characters) and duplicate terms across glossaries, and index sync (root README, chapter README, `[pN]` definitions in the chapter glossary, glossaries linked from the root `GLOSSARY.md`, AI primer indexes). It exits with code 1 if anything is wrong. Ordinary uses of words like 原题 that are unrelated to the source go in its `SOURCE_ALLOWED` list.
