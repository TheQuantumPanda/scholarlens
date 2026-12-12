# Phase 6A.1 implementation report

**Status:** 6A.1a–c implementation and 6A.1d integration review are complete. This is a deterministic local contract foundation, not a provider workflow or research-quality evaluation.

## Implemented scope

`backend/src/scholarlens/core/research_evidence.py` contains the provider-independent research evidence boundary:

- `ResearchScope` accepts one to five unique selected papers. `EvidenceCandidate` names a paper, document, exact completed snapshot, canonical evidence ID, PDF fingerprint, extraction revision, pipeline identity and schema identity.
- `resolve_candidates` loads only explicitly selected candidates through `LocalRepository.completed_snapshot`. It checks candidate identities against the exact persisted snapshot and canonical evidence. Crop references pass through `resolve_snapshot_asset`; missing, corrupt, or foreign-snapshot assets fail closed.
- `assemble_representations` preserves original text and extraction origin, table cell coordinates/header/span data, original image crops, crop asset identity/media type and extraction limitations. Table cells carry the `parser_cells_unverified` limitation. Accepted application-confirmed captions are included as their own canonical evidence object; unresolved and rejected relationships do not become context. One deterministic alias maps to one canonical evidence identity, which can have multiple representations.
- `prepare_manifest(repository, scope, resolved, assembly, requirements, limits)` re-resolves the selected candidates from the authoritative repository before admitting them. It stores the original scope, explicit candidate priority and candidate bindings, including bindings for candidates excluded by capacity. It applies explicit limits for evidence-object count, representation count and representation-content bytes. Atomic accepted caption and visual-target groups are admitted in caller candidate priority order; aliases and serialized records remain canonically ordered. Evidence exclusions and capacity exclusions are separate, and representations are never truncated.
- `PreparedEvidenceManifest` is strict, frozen and versioned. It retains accepted caption-to-target relationship records and validates both endpoints' membership and shared provenance atomically. Its identity is SHA-256 over deterministic canonical JSON; binary payload bytes use deterministic base64 encoding for JSON serialization and hashing. `compute_manifest_identity` independently recomputes the hash. Validation checks scope and source bindings, priority, aliases, representation ordering/identity, canonical payload correspondence, digests, extraction limitations, exact representation policy, uniqueness and capacities. `validate_prepared_manifest` reconstructs and revalidates copied or model-constructed instances.

The repository addition, `LocalRepository.completed_snapshot`, performs an exact `(workspace_id, snapshot_id, status='completed')` lookup in a read transaction. It passes the loaded record to the existing `_load_collection` validation path, which checks evidence JSON against indexed metadata and snapshot/document provenance, validates relationships, and verifies crop assets. It does not select “latest,” change persistence, or weaken existing storage checks.

## D1–D3 and acceptance-gate disposition

- **D1:** Evidence remains application-owned and canonical. The scope supports one to five papers; generated/provider data is not accepted as provenance.
- **D2:** Explicit candidates are assembled deterministically with original text, table cells and/or crops according to requirements, accepted captions, extraction limitations, aliases and bounded capacity. Capacity is reported separately from evidence insufficiency. Missing required visual representations prevent that evidence/context group from entering the manifest.
- **D3:** This milestone stops before retrieval orchestration. Callers supply candidates; it does not query indexes, decompose queries, rank results, or run supplementary retrieval.
- **6A.1 gate:** Deterministic ownership, identity, exact representation, modality, extraction-quality, table-cell/crop, accepted-caption, budget and immutable-manifest cases are covered by focused synthetic repository tests. No empirical semantic or provider behavior is claimed.

## Integration review findings and corrections

The 6A.1d and correction reviews found digest-only payload binding, reconstructed-but-unpersisted evidence acceptance, loss of caller capacity priority, missing final scope and caption-link provenance, policy-incompatible table representations, and default UTF-8 byte serialization failures for genuine image payloads. Preparation now re-resolves candidates through the repository, retains/hashes scope, priority and accepted caption links, enforces exact modality policy, and round-trips genuine PNG and JPEG image fixtures through base64 JSON encoding. Whitespace-only text and tables with no nonblank cell content are excluded while canonical source records remain unchanged.

The exact-snapshot lookup was reviewed against the repository guarantees and exercised for both a selected older completed snapshot and a pending snapshot. The exact completed snapshot remains independently readable when a newer snapshot exists; pending snapshots are not readable through this method.

## Module and dependency boundaries

The new core module uses Python standard-library hashing/JSON and Pydantic contracts, and calls the existing storage repository boundary. It does not import FastAPI, provider SDKs, embedding packages, Docling, PyMuPDF, Torch, Transformers, or image-processing libraries. No dependency or lockfile changes were made. Local image bytes are passed through without image decoding or inference.

## Verification

- Focused Phase 6A.1 suite: `uv run --locked --offline pytest -q tests/test_research_evidence_sources.py` — **31 passed**.
- Complete locked offline backend suite: `uv run --locked --offline pytest -q` — **724 passed, 175 subtests passed**, with one existing Starlette deprecation warning concerning `httpx` in `starlette.testclient`.
- `git diff --check` — passed.

## Guarantees and limitations

The manifest hash is an integrity identifier, not a digital signature or authorization token. Authoritative preparation re-resolves candidates to confirm that snapshots, canonical records and accepted caption links are persisted and current at preparation time; later manifest-only validation cannot query the repository to learn whether the snapshot or asset has since been removed. Assets are digest-checked at resolution and their bytes are rechecked during assembly.

Capacity counts canonical evidence objects, representation groups and representation payload bytes. It does not estimate provider tokens, image token cost, prompt/schema overhead or completion budgets. This milestone does not persist manifests, authorize inference, serialize outbound requests, schedule quotas, perform retrieval, or validate semantic correctness. The test corpus is synthetic and does not establish extraction accuracy or research-answer quality.

## Implemented 6A.2 integration boundary

6A.2 adapts exact-index Phase 5 results into explicit `EvidenceCandidate` records. It preflights persisted index ownership, snapshot, configuration, readiness and runtime binding before embedding; preserves per-query/per-paper candidate pools and coverage; and uses operation-local prepared vectors bound to exact query and configuration identities. Integration deduplicates candidates in retrieval priority order, re-resolves them through the repository, assembles their required representations and calls `prepare_manifest`. One caller-bounded supplementary query may run only for an observed retrieval or representation gap. Provider dispatch, persistence and semantic sufficiency remain outside this boundary.
