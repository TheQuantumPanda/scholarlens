# Migration from V1

## Source traceability

- Original repository: `git@github.com:TheQuantumPanda/scholarlens.git`
- Exact inspected source commit: `e454866449f76ab5b5cba6726efc519fda12242c`
- V1 working tree at Phase 1 inspection: clean.
- V1 is a read-only reference. It is not configured as a V2 remote and no V1 files or secrets were copied in Phase 1.
- The supplied Phase 0 audit is available as `scholarlens-v2-phase0-audit.pdf` in the V2 workspace. It was read for Phase 2A and is ignored by the existing `*.pdf` Git rule.

## Phase 2A completed: domain and ingestion

| V1 source at the recorded commit | V2 destination | Test migration |
| --- | --- | --- |
| `src/scholarlens/models.py` | `backend/src/scholarlens/core/models.py` | Exercised by all three migrated test files |
| `src/scholarlens/pdf.py` | `backend/src/scholarlens/core/pdf.py` | `tests/test_pdf.py` to `backend/tests/test_pdf.py` (1 test) |
| `src/scholarlens/chunking.py` | `backend/src/scholarlens/core/chunking.py` | `tests/test_chunking.py` to `backend/tests/test_chunking.py` (3 tests) |
| `src/scholarlens/candidate_filter.py` | `backend/src/scholarlens/core/candidate_filter.py` | `tests/test_candidate_filter.py` to `backend/tests/test_candidate_filter.py` (13 tests) |

The four source bodies are unchanged except for `scholarlens.core.models` imports in PDF extraction and chunking. A `core/__init__.py` package marker was added. PyMuPDF is the only new direct production dependency. Tests changed imports to the new package. The final candidate-filter test originally invoked V1 `cross_paper.retrieve_cross_paper_evidence`, which is outside this slice. It now applies the same filter predicate directly to the same `RetrievalResult` objects and retains its assertions about filtering, count, text, page, chunk ID, rank, and object identity. The full cross-paper pool behavior must be re-tested when that workflow migrates; Phase 2A does not claim that integration is verified.

Preserved contracts: V1 default/explicit string paper identity, original filename, one-based PDF page numbers, empty pages, 250-word chunks with 30-word overlap, page-bounded deterministic chunk labels, source passages, and the candidate filter's exact thresholds and reason categories. `models.py` retains analysis types because V1 callers use them; no functionality was removed based on apparent current use. No section metadata is invented.

Known limitations remain: PDF text extraction has no OCR or upload limits; whitespace is normalized when forming word chunks; filename stems can collide as paper IDs; chunk IDs are labels, not globally unique database primary keys; candidate filtering can misclassify unusual captions or references. Future persistence must assign owner/workspace/document keys, enforce isolation, retain the original source labels, and handle re-chunking and deletion without stale evidence. These improvements are deferred so this slice preserves tested V1 behavior.

Deliberately excluded: V1's Streamlit UI, local embeddings, Chroma retrieval, cross-paper selection, generation, verification, and other research workflows. They require later provider, storage, and application boundaries and are not dependencies of these four modules. No V1 private PDFs or secrets were copied.

## Sequence (planned)

1. Inventory V1 modules and behavioral tests against the Phase 0 audit. Record contracts and known limitations without rewriting them.
2. Migrate relevant behavioral tests and safe fixtures before moving core extraction, chunking, evidence mapping, structured validation, and comparison logic.
3. Move framework-independent research logic into the single V2 package. Preserve provenance and abstention contracts; use protocols for embeddings, inference, and persistence.
4. Add owner-scoped PostgreSQL/pgvector persistence, private document lifecycle, auth, and durable jobs in staged, separately tested slices.
5. Add Jina and Groq adapters, then frontend workflows, exports, and interactive matrix. Validate end-to-end isolation and provenance.
6. Establish functional parity and evaluation baseline before topic ranking, hybrid retrieval, or verification improvements.

## Migration acceptance criteria

- Existing relevant behavior tests pass against V2, including invalid provider output, foreign evidence IDs, insufficient evidence, paper isolation, and deterministic comparison.
- Provider outputs never become authoritative source metadata; every rendered citation and export resolves to stored evidence.
- Workspace ownership is enforced for documents, retrieval, history, jobs, and exports, including cross-user negative tests.
- Evaluation reports raw counts and limitations; provider-dependent checks are distinguished from offline tests.
- No functionality is dropped merely because its current caller is not obvious.
