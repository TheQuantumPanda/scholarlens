# Migration from V1

## Source traceability

- Original repository: `git@github.com:TheQuantumPanda/scholarlens.git`
- Exact inspected source commit: `e454866449f76ab5b5cba6726efc519fda12242c`
- V1 working tree at Phase 1 inspection: clean.
- V1 is a read-only reference. It is not configured as a V2 remote and no V1 files or secrets were copied in Phase 1.
- The user referenced a supplied Phase 0 audit report, but no such report was available in the supplied V2 workspace or nearby checked paths. Reconcile it before choosing migration order in Phase 2.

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
