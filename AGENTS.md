# AGENTS.md

Guidelines for authoring and reviewing math-for-AI articles in this repository.

## Repository Conventions

- **File naming**: `NN-kebab-case-english-topic.md` (`09-...`, `10-...`), matching the problem number `Problem N`. Articles live in the directory of their chapter, named `chapter-NN-kebab-case-topic/` (e.g. `chapter-01-vector-foundations/`); only cross-chapter files (`README.md`, `GLOSSARY.md`, `AGENTS.md`, `SOURCE-ERRATA.md`) stay at the repo root; tooling lives in `scripts/` and verification scripts in `verify/`.
- **Glossaries**: Each chapter directory and `ai-primers/` has its own `GLOSSARY.md`; the root `GLOSSARY.md` is only an index plus the translation conventions. A term appears in exactly one glossary, the one for the chapter of its earliest source (e.g. 点积 was first introduced in Problem 7, so it lives in chapter 1 and also cites Problem 16). Terms cited only by AI primers go in `ai-primers/GLOSSARY.md`. Each definition is at most two sentences and 100 characters, not counting math or inline code; derivations, examples and caveats belong in the articles.
- **Numbering**: Problem numbers run continuously across chapters (chapter 2 starts at Problem 16). Problems may arrive out of order; the file number is always the problem number, not the arrival order.
- **AI primers**: Background explainers for AI concepts that the math articles mention but do not develop (e.g. CNN architecture) live in `ai-primers/`, separate from the chapter directories. They are not numbered as `Problem N`, use plain kebab-case names (e.g. `convolutional-neural-networks.md`), and are listed in `ai-primers/README.md` and the root README's "AI 背景知识" section. They keep the bilingual style, Notation section, worked example with explicit steps, and closing Key Takeaway, but are not bound to the `Problem N` exercise template.
- **Reading guides**: `reading-guides/<book-slug>.md` maps an external book's chapters to the math they use and to the articles and sections here that cover it (✅ / ◐ / ✗), with the gaps and a suggested path. They are listed in the root README's "配套阅读指南" section. Like other non-article files, every section reference needs its `Problem N` (or `[PN](...)` link).
- **No derived counters**: Do not write problem ranges or counts that must change when an article is added, including guesses about unfinished chapters (e.g. "已加入 Problem 16–19", "第 3 章 (P31–P45)"); point to the index tables instead. A finished chapter may state its final count. The root README's 全书目录 table copies the chapter titles from the book's contents; a chapter not yet started gets — in its 本仓库 column, never a guessed description.

## Adding a Problem (Checklist)

1. **Recompute** every value in the source problem and check its claims (see "Source problems and errata"). Keep the computation as `verify/pNN.py` (two-digit NN): standalone, NumPy only, asserting every given value, step result and final answer the article prints (`np.isclose` at the article's rounding), ending with `print("pNN ok")`. Run it with `uv run --with numpy python -I verify/pNN.py`; the system Python has no NumPy. Throwaway experiments go in a scratch directory outside the repo.
2. **Write** `chapter-NN-.../NN-slug.md` following the skeleton below. If the paste opens a new chapter, do "Starting a chapter" first. Before explaining a side topic, look it up in "Topic homes" below: if it has a home, write the 1–2 sentences this article needs and link the home.
3. **Chapter README**: add a row to the `Problem 索引` table; if the article builds on earlier chapters, add or extend a row of the 衔接 table (see the chapter README skeleton).
4. **Root README**: add a bullet with a relative link (including the chapter directory) and a one-line summary (at most about 60 characters; details belong in the chapter README's 主题 column) under the right module of the chapter, creating a new `### k.` module if none fits.
5. **Glossaries**: in the chapter glossary, add new terms to the matching topic section, symbols to 符号速查, confusing pairs to 易混淆概念对照, and English-only terms to 保留英文的术语. For a term that already exists in this or an earlier chapter's glossary (grep for it), append `[PN][pN]` to its 出处 there instead of adding a row, if the article explains or applies the term rather than just mentioning it. Every glossary that cites `[PN]` defines it at the bottom: `[pN]: ./NN-slug.md` in the article's own chapter, `[pN]: ../chapter-NN-.../NN-slug.md` elsewhere.
6. **SOURCE-ERRATA.md**: if the source has any error or imprecision, add a `## Problem N：中文标题` section with a link to the article and a `原题位置 | 原题内容 | 问题与正确内容 | 文章中的对应位置` table; bare references such as `AI 拓展 §2` in the last column mean that article. Errors in a chapter intro go in the section of the problem it arrived with (原题位置 `章节引言`), or, if the intro arrived alone, in a `## Chapter N 章节引言` section before the chapter's first problem; errors in a chapter summary go in a `## Chapter N 总结` section after the chapter's last problem. A blank Diagram section in the paste is usually an image lost in copying, not a source error: draw your own diagram and do not log it.
7. **Back-links**: if the article corrects or deepens a statement in an earlier article, fix or link it there. If it fills a gap listed in a reading guide (`grep -n '✗\|◐' reading-guides/*.md`), update that row.
8. **Run** `python3 scripts/check.py` and `uv run --with numpy python -I scripts/verify.py` until both pass, then go through "Reviewing an article" below for what they cannot check.

**Reading efficiently**: before writing, read this file plus one reference article ([Problem 17](chapter-02-dot-product/17-interpret-dot-product-as-similarity.md) or [Problem 19](chapter-02-dot-product/19-zero-dot-product-orthogonal-inputs.md)). For other articles you cite, get the outline with `grep -n '^#' <file>` and read only the sections you need. To find where a term is defined, grep the chapter glossaries (`grep -n '术语名' */GLOSSARY.md`) instead of reading them in full.

## Chapters

**Starting a chapter**: a paste that begins with a chapter header (`CHAPTER N: ...` followed by an intro and a key rule) opens a new chapter. The intro and key rule are source text too: check them like a problem, then adapt them for the chapter README.

1. Create `chapter-NN-topic/README.md` (skeleton below) and `chapter-NN-topic/GLOSSARY.md` with the previous chapter's layout: intro linking the earlier glossaries, table of contents, 符号速查, topic sections, 易混淆概念对照, 保留英文的术语, and `[pN]` definitions at the bottom.
2. Add a `## 第 N 章：中文 (Chapter N: English)` section to the root README, before "AI 背景知识", with the English title from the book's contents (the README's 全书目录 table); in that table, replace the chapter's — with a link to the new README. Add a row to the index table in the root `GLOSSARY.md`.
3. Turn the previous chapter README's mention of the next chapter into a link to the new README.

**Finishing a chapter**: after its last problem, fill 本章小结 and 知识图谱与学习路径 in the chapter README, drop the in-progress notes there and in the root README, and check the source's chapter summary, if any (checklist item 6).

Chapter README skeleton (chapter 2 is the reference):

```markdown
# 第 N 章：中文 (Chapter N: English)

Intro paragraph; while the chapter is incomplete, a "> **状态**：..." note.
**核心公式 (Key Formula)** or **核心规则 (Key Rule)**: display equation
Links: chapter GLOSSARY.md, root GLOSSARY.md, root README, previous chapter

## 与前 N 章的衔接 (Where Earlier Chapters Already Used It)
                                    table: 前文位置 | 用到了什么 | 本章展开 (one row per earlier use)
## 本章小结 (Chapter Summary)        table: # | 要点 | 核心结论（含工程边界） | 对应 Problem
## 知识图谱与学习路径 (Knowledge Graph & Learning Path)    Mermaid flowchart + ### 建议学习路径
## Problem 索引 (Problem Index)      table: Problem | 主题 | 难度
```

## Article Structure

Every Problem follows this skeleton (`scripts/check.py` checks the H2 order and the required parts):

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
### k. 常见误区 (Common Pitfalls)     only mistakes the body has not already explained

---

> **核心要点 (Key Takeaway)**:
> **Bold sentence: the problem's conclusion with its key numbers.**
>
> Second paragraph (2–4 sentences): the practical ML/DL meaning, with its limits.
```

- **核心概念入门** is required whenever the article uses math not developed in earlier Problems (e.g. coordinate systems, the exponential function): explain it before the notation and exercise instead of assuming prior knowledge.
- Keep the two-space line breaks after `**难度等级**` and the first line of the Key Takeaway, as in the existing articles.
- The Key Takeaway is a summary, not a second AI section: lists of mechanisms, models and caveats belong in AI 拓展.
- Terms are defined in the chapter GLOSSARY.md, not in a per-article term list.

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
- **Concision**: keep only what helps the reader understand. Explain each point once, where it fits best (not again in the intro, a pitfall and the Key Takeaway); no lists of model or paper names without explanation; no engineering asides that do not use the article's math; no filler or meta commentary (“下面我们来看”“值得注意的是”). Steps with intermediate calculations, derivations and the conditions of a claim are never cut for length.
- **Formula preconditions**: state the assumptions of formulas that are often quoted without them, e.g.
  - $\operatorname{Var}(\mathbf{w}\cdot\mathbf{x}) = \lVert\mathbf{w}\rVert^2$ needs input components that are uncorrelated, zero-mean and unit-variance;
  - a dead ReLU has $z < 0$ for *all* inputs, not for one sample;
  - the covariance $\frac{1}{N}\mathbf{X}^T\mathbf{X}$ needs column-centered $\mathbf{X}$;
  - gradient accumulation equals the full-batch gradient only with a summed loss or after dividing by the number of micro-batches (and BatchNorm statistics still differ);
  - merging two linear layers $\mathbf{W}_2\mathbf{W}_1$ ($k$-dimensional middle) saves compute only when $mn < k(m+n)$; FlashAttention saves HBM traffic, not FLOPs.
- **Specific models, papers and numbers** (Gemma, LLaMA, Qwen, a percentage, a year): name the model version and keep only what you have verified; otherwise write a general statement ("部分模型…"). Most factual errors found in review were of this kind.
- **Words to avoid**: 点乘 (ambiguous: write 点积 for the dot product, 逐元素乘法 for the Hadamard product); 本章 / 上一章 / 后续章节 when you mean one problem (write 本题 / 本文 / 上一题 / a link; 本章 means a real chapter); exclamation marks and dramatic words (致命, 武器, 瞬间): the tone is neutral.
- **Source problems and errata**: Each `Problem N` is adapted from an external English exercise that readers never see, and the pasted source often contains errors. Articles present only the correct content: never quote the source, refer to it ("原文" / "原解答"), or point out its mistakes; a mistake that readers commonly make may still be taught as a general pitfall. A `#### 题意解读 (Reading the Problem)` table, if present, interprets the article's own problem statement. Log every error or imprecision in [SOURCE-ERRATA.md](SOURCE-ERRATA.md) (checklist item 6).

## Topic homes

Each topic below is taught in full in one place; elsewhere, write the 1–2 sentences the article needs and link the home. When an article would repeat a home at length, deepen the home instead. Add a row when a new topic starts recurring.

| Topic | Home |
| --- | --- |
| Length inflates the dot product → normalization, MIPS, QK-Norm | Problem 17 AI 拓展 §1 |
| High-dimensional near-orthogonality, $1/\sqrt{d}$ | Problem 13 AI 拓展 §5 |
| Multicollinearity | Problem 19 AI 拓展 §4 |
| Determinant and signed angle | Problem 17 概念入门 §3 |
| GPU arithmetic intensity, roofline, GEMV vs. GEMM | Problem 38 AI 拓展 §1 |
| Tiling, SRAM/HBM, FlashAttention | Problem 43 |
| `nn.Linear` (out, in) vs. Keras (in, out) layout | Problem 39 AI 拓展 §1 |
| Linear collapse (stacked linear layers = one layer) | Problem 42 (bottleneck rank, output plane, degrees of freedom, what breaks the collapse: Problem 49) |
| LoRA, low rank, SVD | Problem 45 |
| Residual connections, $\mathbf{I} + \mathbf{J}_F$ | Problem 14 AI 拓展 §1 |
| CNN basics (channels, weight sharing, cross-correlation) | [ai-primers/convolutional-neural-networks.md](ai-primers/convolutional-neural-networks.md) |
| Derivatives, chain rule, backpropagation | [ai-primers/backpropagation.md](ai-primers/backpropagation.md) |
| Softmax: definition and saturation; relative scores | Problem 15 AI 拓展 §2; Problem 17 AI 拓展 §2 |
| Decision boundary: w is its normal, b moves it by abs(b)/‖w‖ | Problem 12 AI 拓展 §3 (nearest point, axis vs. normal shift: Problem 48 概念入门 §1) |
| No bias: points on a ray from the origin get the same sign | [ai-primers/neuron-forward-pass.md](ai-primers/neuron-forward-pass.md) §2.2 (deep bias-free networks: Problem 48 AI 拓展 §1) |
| Checking a hand-computed Wx: row and column views, checksum | Problem 34 概念入门 §1; Problem 31 Step 8 |
| Parameter inventory: a Transformer block (12d² + 13d), whole-model counts (GPT-2 small, LLaMA-7B) | Problem 50 AI 拓展 §1–§2 |
| Reading a weight heatmap: symmetric diverging colour scale, sensitivity vs. contribution, permutation symmetry of hidden units | Problem 51 |
| Parameter count → memory (weights, gradients, optimizer states) and FLOPs (2 per weight forward, ≈ 6 training) | Problem 46 AI 拓展 §2–§3 |
| What a layer is: a column of neurons in a diagram, one `nn.Linear` (incoming edges + biases) in code; counting layers | [ai-primers/convolutional-neural-networks.md](ai-primers/convolutional-neural-networks.md) §1.2 (linear layer vs. linear map and linear model: Problem 46 概念入门 §1) |
| LLM inference: generation loop, decoding strategies (temperature, top-k/top-p/min-p, beam search), KV cache (why it is exact, size, compression routes), decode speed from bytes read, quantization, speculative decoding | [ai-primers/llm-inference.md](ai-primers/llm-inference.md) (KV cache formula and MQA/GQA: Problem 30 AI 拓展 §2; GEMV vs. GEMM, roofline: Problem 38 AI 拓展 §1) |
| What "learned" means: parameters vs. hyperparameters vs. activations; one update ΔW_ij = −η δ_i x_j | Problem 1 概念入门 §3; [ai-primers/backpropagation.md](ai-primers/backpropagation.md) §3 (initial vs. trained W, ΔW heatmap: Problem 51 概念入门 §3) |

## Reviewing an article

What the scripts cannot check, in the order that finds the most errors:

1. **Claims**: every sentence that says "always", "only", "never", "唯一", "一定" or compares methods: is it true without extra assumptions? (see "Formula preconditions").
2. **Model and paper facts**: version, year and mechanism (see "Specific models, papers and numbers").
3. **Cross-reference content**: `python3 scripts/check.py --refs <file>` prints each reference with its target heading; confirm the target is about what the sentence says.
4. **Diagrams**: print each column's display width (CJK counts 2) and compare with the data.
5. **Duplication**: is a topic from "Topic homes" taught again at length?
6. **Glossary back-citations**: terms the article explains cite `[PN][pN]`.

## Tooling

- `python3 scripts/check.py` (standard library only; its docstring lists every check) exits with code 1 if anything is wrong. It verifies:
  - links and anchors, cross-references, `$` balance, tables, glossary limits and placement, and index sync;
  - the article skeleton: H2 order, 难度等级 / 逐步解析, the closing Key Takeaway, and the two-space line breaks;
  - ASCII diagrams: nothing that must line up may follow Chinese text in a ```text block (program output after a code block or a `运行输出：` label is exempt);
  - wordings to avoid (`TERMS`, with `TERMS_ALLOWED` for deliberate uses) and chapter words (上一章 / 下一章 / 后续章节 / 本章节, and 本章 in chapter 1);
  - the root README budget: one line and at most 60 characters after the link.

  Its warnings (Key Takeaway first paragraph over 200 characters, article over 40,000 bytes) do not affect the exit code. Ordinary uses of words like 原题 that are unrelated to the source go in its `SOURCE_ALLOWED` list.
- `python3 scripts/check.py --refs [file|dir ...]` lists every `AI 拓展 §k` / `概念入门 §k` / `Step k` reference with the heading it points to. Run it on each article you touch and confirm every target is about what the sentence says.
- `uv run --with numpy python -I scripts/verify.py [path ...]` runs every `verify/pNN.py` and the articles' Python blocks; statements that need torch are skipped. It compares printed values with `print(...)  # value` comments, `运行输出：` blocks and trailing `#` output listings. On a print line, start the comment with the printed value (`# (3, 3)：说明`) or with words. Put `<!-- verify: skip -->` (invisible to readers) on the line before a block that is only a fragment.
- Neither tool judges whether a claim is true or a reference target is right in substance, and neither checks derived counters: that is what "Reviewing an article" is for.

## Commits

Commit only when asked, directly on `main`, after `scripts/check.py` passes: one commit per batch of work, with a subject `docs: <imperative summary>` and a short prose body on what changed and why. Push only when asked.
