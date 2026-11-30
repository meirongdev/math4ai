# AGENTS.md

Guidelines for authoring and reviewing math-for-AI articles in this repository.

## Repository Conventions

- **File naming**: `NN-kebab-case-english-topic.md` (`09-...`, `10-...`), matching the problem number `Problem N`. Articles live in the directory of their chapter, named `chapter-NN-kebab-case-topic/` (e.g. `chapter-01-vector-foundations/`); only cross-chapter files (`README.md`, `GLOSSARY.md`, `AGENTS.md`, `SOURCE-ERRATA.md`) stay at the repo root.
- **AI primers**: Background explainers for AI concepts that the math articles mention but do not develop (e.g. CNN architecture) live in `ai-primers/`, separate from the chapter directories. They are not numbered as `Problem N`, use plain kebab-case names (e.g. `convolutional-neural-networks.md`), and are listed in `ai-primers/README.md` and the root README's "AI 背景知识" section. They keep the bilingual style, Notation section, worked example with explicit steps, and closing Key Takeaway, but are not bound to the `Problem N` exercise template.
- **Index sync**: Whenever adding or renaming an article, update [README.md](README.md) under the appropriate chapter and module section with a relative link (including the chapter directory) and one-line summary. When a chapter is added, create its `chapter-NN-.../README.md` summary and add a chapter section to the root README.

## Article Structure

Follow the established template used across `01`–`08`:

1. **Title & Intro**: `# 中文标题 (English Title)` followed by a concise motivation connecting the math topic to AI/deep learning.
2. **Conceptual Bridge** (when needed): If the article introduces foundational math not covered in earlier chapters (e.g., coordinate systems), explain it before the notation/exercise rather than assuming prior knowledge.
3. **Notation**: `## 数学符号说明 (Notation)` listing vectors (`\mathbf{x}`), scalars, and operators used in the article.
4. **Worked Exercise**: `## 实践练习 (Problem N)` containing:
   - `### 练习标题 (English Title)`
   - `**难度等级**` and `**核心概念**`
   - `#### 问题描述 (Problem Statement)` and `#### 给定数值 (Given Values)`
   - `#### 逐步解析 (Step-by-Step Solution)` with numbered steps and explicit intermediate calculations
5. **Key Takeaway**: Closing `> **核心要点 (Key Takeaway)**:` blockquote summarizing the practical ML/DL meaning.

## Writing & Technical Rigor

- **Bilingual terminology**: Write prose in Simplified Chinese; include English terms in parentheses on first mention (e.g., `特征空间 (Feature Space)`) and bilingual headings.
- **LaTeX formatting**: Use `$...$` for inline math and `$$...$$` for display equations; format vectors in bold (`\mathbf{x}`, `\mathbf{w}`).
- **Cross-references**: Cite earlier chapters as `Problem N` when building on their definitions.
- **Technical accuracy checks** before finalizing any article:
  - Verify real-world ML examples (e.g., embedding similarity reflects semantic co-occurrence, not spelling).
  - Distinguish **column-wise feature scaling** (Z-score / Min-Max for heterogeneous feature scales) from **sample-wise L2 normalization** (unit-length projection) and **L2 weight decay** (regularization against overfitting).
  - State the exact role of architectural mechanisms (e.g., $1/\sqrt{d_k}$ prevents dot-product variance growth / Softmax saturation; LayerNorm or QK-Norm controls vector magnitudes).
  - Note domain/quadrant constraints on formulas (e.g., $\arctan(y/x)$ assumes $x > 0$; use `atan2(y, x)` for general quadrants).
- **Source problems and errata**: Each `Problem N` is adapted from an external English exercise that readers never see. Recompute every value in the source and check its claims before writing. Articles present only the correct content: never quote the source, refer to it ("原文" / "原解答"), or point out its mistakes. A `#### 题意解读 (Reading the Problem)` table, if present, interprets the article's own problem statement (`题目中的说法 | 数学上在问什么 | 要做的事`). Record every error or imprecision found in the source in [SOURCE-ERRATA.md](SOURCE-ERRATA.md) under that problem, with the location of the correct content in the article. A mistake that readers commonly make may still be taught in the article as a general pitfall.
