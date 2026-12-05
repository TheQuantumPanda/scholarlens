# ScholarLens V2 agent instructions (Codex and Antigravity)

- V1 is a read-only reference. All implementation changes belong exclusively to V2. Never edit, clean, commit, or migrate files in V1 in place.
- Inspect current code and Git state before changes. Keep scope narrow; distinguish implemented behavior from plans and report actual verification.
- Preserve evidence provenance and strict validation contracts. Never invent source metadata, citations, page numbers, chunk IDs, or document identities. The application owns provenance; provider output does not.
- Preserve paper and workspace isolation at every data boundary. Enforce ownership before document retrieval, jobs, history, or export.
- Verification must fail closed. Explicitly represent insufficient evidence; do not render unsupported claims as verified.
- Migrate relevant V1 behavioral tests before changing important research logic. Do not delete functionality solely because it appears unused; investigate its callers and tests first.
- Keep the single Python backend package, research core independent of FastAPI/providers, and adapters behind narrow protocols when those modules are introduced.
- Maintain Linux, macOS, and Windows compatibility. Avoid absolute user paths and shell-specific application behavior.
- Never commit credentials, API keys, private PDFs, uploaded content, generated local artifacts, or local environment files. Use templates with empty values.
- Keep dependencies intentional and reproducible with uv and npm lockfiles. Do not add infrastructure or heavy local ML runtimes without an approved need.
- Update architecture and decision documents when decisions change. Avoid scope creep and premature abstractions.
- Repository strategy: V1 and V2 keep separate local directories and unrelated Git histories but intentionally share `https://github.com/TheQuantumPanda/scholarlens.git`. Configuring this existing repository as V2's `origin` is intentional and authorized. Remote `main` is V1 and must remain untouched; remote `v2` is the stable V2 development branch. The V2 baseline commit is `0c60ca6`.
- Start future V2 feature branches from `v2` and target every V2 pull request at `v2`, never `main`. The current Phase 3A local branch is `feat/v2-jina-embeddings`.
- Do not remove or modify Git remotes, rename branches, reset history, commit, push, merge, or otherwise change Git metadata without explicit user authorization. Do not provision services unless asked. This repository strategy supersedes earlier separate-GitHub-repository and no-V1-origin guidance.
