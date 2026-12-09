# Evaluation & Diagnostic Methodology

ScholarLens is developed as a capstone research project. As part of its engineering process, intermediate development phases included controlled diagnostic evaluations to measure retrieval efficacy, grounding failures, and claim-verification behavior.

This document describes the evaluation methodology, datasets, metrics, and experimental results obtained during the Phase 5B and Phase 6 development evaluations.

---

## Evaluation Dataset & Scope

The development evaluation was conducted on a diagnostic corpus of **three scientific papers** in the domain of Retrieval-Augmented Generation:
1. *A Comprehensive Survey of Retrieval-Augmented Generation (RAG) Evolution, Current Landscape and Future Directions* (Survey paper)
2. *RP-2: Retrieval-Augmented Generation for Knowledge-Intensive Tasks*
3. *RP-1: Dense Passage Retrieval for Open-Domain Question Answering*

### Reference Question Suite
A benchmark of **12 diagnostic questions** was manually authored to test specific multi-paper reasoning behaviors ([`tests/fixtures/phase6a_end_to_end_reference.json`](../tests/fixtures/phase6a_end_to_end_reference.json)):

| Category | Questions | Expected Behavior |
| --- | --- | --- |
| **All-Three Papers Answerable** (`all_three`) | `q1`, `q2`, `q3`, `q6` (4 questions) | All three papers contain relevant evidence; requires multi-paper synthesis. |
| **Two Papers Answerable** (`exactly_two`) | `q5`, `q7`, `q8`, `q9` (4 questions) | Exactly two papers contain relevant evidence; requires comparative synthesis across two papers and abstention on the third. |
| **One Paper Only** (`one`) | `q4`, `q10` (2 questions) | Only one paper discusses the topic; cross-paper comparison is invalid, system must abstain with an insufficient-comparison notice. |
| **No Papers Answerable** (`none`) | `q11`, `q12` (2 questions) | Completely unanswerable from the corpus; system must abstain without hallucinating. |

Total: **8 answerable questions** (where a comparison across >= 2 papers is valid) and **4 unanswerable questions** (where < 2 papers contain evidence). Across the 12 questions, there were **22 expected paper-evidence targets**.

---

## Evaluation Methodology

### 1. Retrieval Coverage Evaluation
- Evaluates whether semantic retrieval (with Top-3 candidates per paper) successfully returns useful evidence passages for each expected paper.
- Each retrieved chunk was audited against manual passage-level judgments ([`tests/fixtures/phase5b_rag_retrieval_devset.json`](../tests/fixtures/phase5b_rag_retrieval_devset.json)).
- **Retrieval Failure**: Declared when fewer than 2 expected papers yield useful evidence, making valid comparison impossible.

### 2. Evidence & Claim Auditing
- Generated structured claims were audited against cited passages:
  - `SUPPORTED`: Every factual assertion in the claim is directly supported by the cited passage.
  - `UNSUPPORTED`: Claim asserts facts contradicted by or absent from the passage, or exaggerates qualifiers (e.g., turning a proposal into an empirical result).
  - `INSUFFICIENT_EVIDENCE`: Passage is partially relevant but does not substantiate the full claim.

### 3. Claim Verifier Evaluation
- Measures whether the secondary claim-verification step correctly identifies unsupported claims or erroneously rejects supported claims:
  - **Verifier False Approval**: Verifier approves an unsupported claim.
  - **Verifier False Rejection**: Verifier rejects a factually supported claim.
  - **Unsupported-Claim Escape**: An unsupported claim bypasses verification and is displayed to the user.

---

## Phase 6E Development Evaluation Results

The evaluation framework, diagnostic schemas, and reference question dataset were authored in Phase 6A ([`tests/fixtures/phase6a_end_to_end_reference.json`](../tests/fixtures/phase6a_end_to_end_reference.json)). The final diagnostic evaluation results reported below were evaluated in Phase 6E on this 12-question benchmark:

| Metric | Score | Percentage | Definition & Interpretation |
| --- | :---: | :---: | --- |
| **Answerable Question Completion** | **2 / 8** | 25.0% | Proportion of answerable questions that successfully generated a valid, verified comparison. |
| **Correct Abstention Rate** | **4 / 4** | 100.0% | Proportion of unanswerable questions where the system correctly abstained. Zero false comparisons produced. |
| **Expected-Paper Retrieval Coverage** | **9 / 22** | 40.9% | Proportion of expected paper targets that successfully retrieved useful evidence. |
| **Retrieval Failure Rate** | **6 / 8** | 75.0% | Proportion of answerable questions where retrieval failed to supply sufficient evidence from at least 2 papers. |
| **Unsupported-Claim Escape Rate** | **1 / 3** | 33.3% | Proportion of audited unsupported claims that escaped verification and were rendered in the output. |

### Failure Analysis

1. **Retrieval Bottleneck (Primary Failure Mode)**:
   - In 6 out of 8 answerable questions, dense retrieval failed to retrieve relevant chunks into the Top-3 candidate slots for at least two papers.
   - Because ScholarLens enforces strict abstention when evidence is insufficient, retrieval failures directly caused the low completion rate (2/8). The system chose to abstain rather than hallucinate.

2. **Conservative Safe Abstention**:
   - The system achieved a **100% correct abstention rate (4/4)** on questions lacking multi-paper support.
   - When evidence was missing or limited to a single paper, ScholarLens consistently outputted the scoped insufficient-evidence notice.

3. **Verifier Escape**:
   - Across audited claims, 1 out of 3 unsupported claims escaped model verification. This confirms that automated claim verification is an imperfect heuristic and does not replace human inspection of raw passages.

---

## Methodological Limitations

When interpreting these results, several critical limitations must be kept in mind:

- **Small Sample Size (Small Denominators)**: The benchmark consists of 12 questions and 3 papers. Metrics with small denominators (such as 1/3 or 2/8) indicate specific diagnostic observations during development, not statistically definitive performance bounds.
- **Narrow Domain Scope**: The evaluation was restricted to computer science papers on RAG. Performance on other scientific disciplines (e.g., medicine, economics, physics) has not yet been tested.
- **Advisor-Assisted Annotations**: Ground-truth labels were created with advisor guidance during internal development; they do not represent double-blind multi-annotator expert consensus.
- **Development vs. Capstone Evaluation**: These diagnostic experiments were used to guide pipeline design. A comprehensive, formal evaluation on a larger benchmark is planned for the final capstone stage.

---

## Reproducibility & Committed Artifacts

- **Committed Fixtures**:
  - [`tests/fixtures/phase6a_end_to_end_reference.json`](../tests/fixtures/phase6a_end_to_end_reference.json): Ground-truth expectations for the 12 benchmark questions.
  - [`tests/fixtures/phase5b_rag_retrieval_devset.json`](../tests/fixtures/phase5b_rag_retrieval_devset.json): Passage-level relevance annotations.
  - [`tests/fixtures/cross_paper_rag_sizes.json`](../tests/fixtures/cross_paper_rag_sizes.json): Synthetic size-equivalent passages for token budget testing.
- **Evaluation Logic**:
  - Offline evaluation parsing, diagnosis, and aggregation are implemented in [`src/scholarlens/evaluation.py`](../src/scholarlens/evaluation.py).
  - Diagnostic test cases in [`tests/test_evaluation.py`](../tests/test_evaluation.py) verify scoring logic deterministically.
- **Local Artifacts**:
  - Detailed evaluation run JSON files and provider audit traces are saved under `artifacts/evaluation/` (excluded from Git via `.gitignore`).

---

## Multimodal Retrieval Benchmark CLI (`scripts/benchmark_multimodal.py`)

For comparing default `BAAI/bge-small-en-v1.5` text retrieval against experimental `Qwen/Qwen3-VL-Embedding-2B` multimodal retrieval (text chunks + rendered PDF page images), ScholarLens includes a reproducible CLI benchmark script:

```bash
uv run python scripts/benchmark_multimodal.py path/to/paper.pdf \
  --query "What is the Transformer model architecture diagram?" \
  --query "What BLEU scores does the Transformer achieve on WMT 2014 English-to-German?" \
  --top-k 5
```

### Verified Local Execution Sample

Executed on `1706.03762v7.pdf` (15 pages, 35 text chunks, 15 rendered pages at 120 DPI) on Linux (`x86_64`) with an NVIDIA GeForce RTX 4050 Laptop GPU (`SCHOLARLENS_QWEN_QUANTIZATION=auto` → 4-bit NF4):

- **PDF text extraction & page rendering**: `0.70s`
- **BGE-small indexing**: `5.15s` (query latencies: `45.7ms`, `8.1ms`)
- **Qwen3-VL-2B multimodal indexing**: `11.34s` (query latencies: `49.4ms`, `44.0ms`)
- **Observed modality score gap**: Relevant text chunks scored lower cosine distances (`0.2502–0.3856`) than matching `page_image` hits (`p3` at `0.3608` for the architecture diagram query; `p8` at `0.3581` for the BLEU table query), demonstrating why `MultimodalRetriever` reserves up to 2 visual slots during balanced global queries.

This single-paper execution verifies script functionality and timing/distance behavior on local hardware; it is not a comprehensive accuracy benchmark. No saved seven-question benchmark log is stored in the repository.
