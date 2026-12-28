# Phase 6C.5b.1b implementation report

## Outcome

Implemented a separately identified text-only representation and indexing path for Configuration B using the existing local embedding runtime and SQLite vector infrastructure. Visual evidence is excluded before embedding. No benchmark corpus index, real embedding model, or live inference was run. Existing multimodal index identities and schema v9 remain unchanged.

## Baseline and implementation

Read-only Git inspection found branch `feat/v2-phase6c-research-synthesis` at `a6c33efcefc55075c9405746ce7d837c2b7a5322`. Existing Phase 6C.5b.1a modifications and the untracked `evaluation/phase6c5/` directory were preserved.

- `backend/src/scholarlens/core/retrieval.py` defines `canonical-text-only-v1` and retains the existing `canonical-multimodal-v1` identity.
- `backend/src/scholarlens/embedding/planning.py` plans original text, accepted caption text and usable table cells. Tables use a deterministic cells-only representation with canonical table evidence identity, headers, cell coordinates and structure. Figure crops and table crops are not resolved. Figures and crop-only tables are excluded with explicit reasons. Caption text remains one representation under its original text evidence ID; captions are not duplicated into table cell inputs. Representation hashes bind policy and input text; caption target IDs are included in text-only provenance.
- `backend/src/scholarlens/embedding/service.py` derives a policy-specific configuration using `dataclasses.replace`, preserving runtime identity fields. Prepared query vectors and index queries retain the existing full configuration identity checks. `IndexBuildOutcome` reports elapsed construction time and indexed/excluded counts; storage bytes and embedding token usage are `None` because these runtimes do not reliably report them.
- `backend/src/scholarlens/storage/retrieval.py` re-derives text-only inventory, hashes, exclusions and provenance from the current canonical snapshot at index construction and readiness validation. A text-only vector must exactly match the eligible canonical inventory. Existing uniqueness/replacement is scoped to workspace, document, snapshot and configuration identity, so multimodal and text-only indexes coexist and rebuilding B cannot replace C/D's multimodal identity.
- `backend/src/scholarlens/core/research_evidence.py` provides text-only assembly requirements and excludes figure crops at assembly and preparation boundaries without changing the persisted `AssemblyRequirements` shape or manifest identity.
- `backend/src/scholarlens/core/inference.py` adds `serialize_text_only_manifest_request`, which validates that a manifest has only text and structured table-cell representations before invoking the existing typed serializer.
- `backend/tests/test_local_embedding.py` adds deterministic planner, no-image-input, coexistence, query-identity, provenance-rejection, table/caption manifest and typed payload tests.
- `docs/phase6-architecture.md` records the policy and boundaries. Phase 6C.5b.1a files and documentation are retained.

## Policy and compatibility

`canonical-text-only-v1` is the only new policy. The derived configuration identity changes only through `EmbeddingConfiguration.evidence_representation`; model ID/revision, runtime, implementation, dimensions, normalization, preprocessing, pooling and query configuration remain those of the active runtime. The default remains the runtime's multimodal configuration. The legacy `canonical-v1` identity remains accepted with multimodal planning semantics for existing persisted and synthetic configurations; it is not treated as text-only.

Text-only table serialization includes eligible structured cell text, headers and positions but no crop. Canonical captions are embedded once as their own text evidence, including when linked to a figure or table. The index provenance records accepted caption target identities and is rechecked against canonical relationships. B's query path selects the policy-specific configuration and index; it does not query a multimodal index and filter results afterward. Existing canonical ranking and per-paper top-k behavior are unchanged.

Assembly uses cells-only table requirements and disables figure crops. The text-only request serializer rejects figure sources or image representations before model-facing serialization. The manifest and typed request preserve canonical IDs and accepted caption relationships where their target and caption are assembled together.

## Verification

Focused policy command:

```bash
uv run --project backend pytest -q backend/tests/test_local_embedding.py -k text_only
```

Result: **2 passed, 22 deselected in 0.37s**; command elapsed 0.658s. No warnings or failures.

Directly affected regression command, including the 6C.5b.1a tests:

```bash
uv run --project backend --locked --offline pytest -q \
  backend/tests/test_local_embedding.py \
  backend/tests/test_research_evidence_sources.py \
  backend/tests/test_research_preparation.py \
  backend/tests/test_research_retrieval.py \
  backend/tests/test_typed_research_inference.py \
  backend/tests/test_evaluation_no_evidence.py
```

Result: **112 passed in 10.75s**; command elapsed 11.086s. No warnings or failures. An initial run found legacy `canonical-v1` fixtures rejected by the new allowlist; the planner was corrected to retain their existing multimodal behavior, and the full command then passed. Added assertions also verify B rebuild isolation and rejection of a figure-bearing manifest by the text-only serializer.

## Limitations and deferred work

- Synthetic tests establish planner, persistence, compatibility, manifest and payload structure only. They do not measure real embedding relevance, benchmark retrieval quality, index construction cost, or scientific accuracy.
- The existing SQLite schema stores representation provenance, while no reliable per-index byte accounting or embedding token usage is available; both are explicitly unavailable in `IndexBuildOutcome`.
- Retrieval diagnostics continue to use existing coverage/exclusion records. No new evaluation report or aggregate scoring format is introduced.
- Phase 6C.5b.1c runner integration, B/C/D workflow orchestration, actual benchmark index construction, the live pilot and Phase 6C.5b.2 scoring remain deferred.
