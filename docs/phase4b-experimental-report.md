# Phase 4B — Local Docling + PyMuPDF feasibility report

**Disposition: `PARTIAL_FEASIBILITY_SUCCESS`.** The isolated CPU pipeline converts the approved 30-page corpus offline, meets the warm CPU throughput and parser memory targets, preserves stable identities across repeated runs, and recovers the synthetic raster phrase with RapidOCR. The frozen ground truth is not sufficient to score all required table, figure and caption gates; measured coordinate and text defects also prevent a full pass. This establishes local technical feasibility, not production readiness.

## Environment and repository

- Branch `v2`, HEAD `9e437b26cfe73f429e62973b6102cba146feaf8b`; worktree was clean at start. Read-only `git ls-remote origin` confirmed `v2` at that commit and `main` at expected V1 `e454866449f76ab5b5cba6726efc519fda12242c`.
- Linux x86_64; Python 3.11.16 reused through uv; uv 0.13.13; Git 2.56.1. AMD Ryzen 7 7435HS, 8 physical / 16 logical cores. 23 GiB RAM, about 11 GiB available before the experiment; 345 GiB filesystem space available.
- NVIDIA GeForce RTX 4050 Laptop GPU, driver 620.85.02, 6,141 MiB VRAM (2,168 MiB free at inspection). The NVIDIA driver reports CUDA capability, but the experiment installed CPU-only PyTorch `2.9.1+cpu` and torchvision `0.24.1+cpu`; `torch.version.cuda is None` and `torch.cuda.is_available()` is false. No CUDA runtime was installed or tested.
- The existing baseline is unchanged [`extract_pdf_pages`](../backend/src/scholarlens/core/pdf.py#L15), returning page-numbered `PageText`. Existing PDF tests are in [`backend/tests/test_pdf.py`](../backend/tests/test_pdf.py). The experiment reuses this function directly.
- Production backend manifests, locks and source were not changed. Remote refs were checked without fetch or local Git metadata changes. V1 was not accessed or modified.

## Isolated environment and model artifacts

The isolated manifest and lock live in [`experiments/phase4b/pyproject.toml`](../experiments/phase4b/pyproject.toml) and [`experiments/phase4b/uv.lock`](../experiments/phase4b/uv.lock); its `.venv` is Git-ignored. Docling Slim 2.156.0 is pinned with `cli`, `convert-core`, `format-pdf`, `models-local` and optional `feat-ocr-rapidocr-onnx`; PyMuPDF is pinned at 1.28.2. The extras were checked against the release package metadata and lock: `format-pdf` supplies `docling-parse` and `pypdfium2`; `models-local` includes torch/torchvision; `convert-core` brings numpy, Pillow, rtree and SciPy. `convert-core` was added after the initial slim resolution failed during spatial postprocessing because `rtree` was missing. The selective package then ran the standard PDF pipeline; full `docling` was unnecessary. Package extras and PDF pipeline requirements are documented by [Docling’s 2.156.0 package metadata](https://pypi.org/project/docling-slim/2.156.0/) and [Docling Slim packaging guide](https://github.com/docling-project/docling/blob/main/docling/.agents/skills/docling/references/slim-packaging.md).

The manifest uses an explicit named `pytorch-cpu` index with `torch` and `torchvision` source mappings. The reviewed lock resolves Linux CPython 3.11 wheels and contains no CUDA runtime, NVIDIA packages or Triton. `uv sync --locked` installed 89 locked packages. Installed virtual environment size was about 1.6 GiB (torch about 700 MiB; ONNX Runtime about 73 MiB). A clean download cache estimate was not separately measured; actual package transfer totals are unavailable from this run. The locked PyTorch wheels are the dominant package downloads (roughly 0.9 GiB combined based on wheel metadata); use 1.2–1.6 GiB as a conservative package-download planning range, not a measured transfer quantity. The isolated venv plus model directory used about 2.2 GiB. This is within the 8 GiB additional-disk planning ceiling; package and model downloads remain estimated below 3 GiB including PDFs.

Docling pipeline was `StandardPdfPipeline` with `ThreadedDoclingParseDocumentBackend`, CPU accelerator, 8 threads, accurate TableFormer and cell matching; OCR was off for the main run. Remote services and external plugins were disabled, as were picture classification/description, chart extraction, code and formula enrichment. Local artifacts were explicitly selected. Docling documents `artifacts_path` as the local model directory and accurate TableFormer as the higher-quality mode ([pipeline options](https://docling-project.github.io/docling/reference/pipeline_options/)).

Resolved model artifacts in `artifacts/phase4b/run-001/models`:

| Artifact | Identity / revision | License in model card | Size | SHA-256 |
|---|---|---|---:|---|
| Layout Heron | `docling-project/docling-layout-heron` @ `8f39ad3c0b4c58e9c2d2c84a38465abf757272d8` | Apache-2.0 | 171,658,996 B | `00333a43451945aaf89db8ca9c0a17e75d1537c17db60fdb91aa95f4c7929e0c` |
| TableFormer Accurate | `docling-project/docling-models` @ `fc0f2d45e2218ea8b739b1260b1711b3d65ef338` | CDLA-Permissive-2.0 | 212,758,388 B | `2a7d6c924b3cd12fb99a09280ca9c33a89c5d60b93253617d2e088c1a40374d9` |
| TableFormer Fast (extra) | same model repo/revision | CDLA-Permissive-2.0 | 145,453,276 B | `3119563aab5a7c96fda4d621119b63fd8806272b86c30936d15507616422f718` |
| RapidOCR detector | `PP-OCRv6_det_small.onnx` | upstream metadata not established here | 9,929,594 B | `090f04abcd9d9a7498bc4ebf677e4cb9bdce1fe4197ddb7e529f1ef44e1ff94f` |
| RapidOCR recognizer | `PP-OCRv6_rec_small.onnx` | upstream metadata not established here | 21,234,383 B | `6f327246b50388f3c176ae304bd95767ea6dc0c9ae92153ef8cbe210b3c14884` |
| RapidOCR classifier | `ch_ppocr_mobile_v2.0_cls_mobile.onnx` | upstream metadata not established here | 585,532 B | `e47acedf663230f8863ff1ab0e64dd2d82b838fceb5957146dab185a89d6215c` |

The TableFormer Accurate revision in the historical table above was transcribed incorrectly. The preserved local Hugging Face cache metadata records `fc0f2d45e2218ea24bce5045f58a389aed16dc23`. The current extraction runtime manifest uses that revision. The checkpoint's SHA-256 remains `2a7d6c924b3cd12fb99a09280ca9c33a89c5d60b93253617d2e088c1a40374d9`, as independently verified against the file bytes. Historical measurements and outputs are unchanged.

The model directory measured 600 MiB. Model download was about 560 MiB plus a partial, unintended 67,044,305-byte Heron ONNX file left by an interrupted CLI download; the actual used pipeline selected the PyTorch Heron checkpoint. The CLI also fetched the unused TableFormer Fast checkpoint. Including the interrupted artifact, OCR files and papers, observed downloads remain comfortably below the approved 3 GiB ceiling. Runtime model cache was the 600 MiB local model directory; incomplete downloads are preserved as run artifacts and were not used. Model license identifiers come from the downloaded Heron and TableFormer model cards ([Heron](https://huggingface.co/docling-project/docling-layout-heron), [Docling models](https://huggingface.co/docling-project/docling-models/tree/v2.3.0)).

### Reproduction commands (not part of backend install)

```bash
cd experiments/phase4b
uv python find 3.11
uv sync --locked
uv run --locked docling-tools models download layout tableformer -o ../../artifacts/phase4b/run-001/models
uv run --locked docling-tools models download rapidocr --rapidocr-backend-lang onnxruntime:en --rapidocr-model-size small -o ../../artifacts/phase4b/run-001/models
```

Use `DOCLING_ARTIFACTS_PATH`, `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, fixed thread environment variables, and run the script with `--output` pointing at a new `artifacts/phase4b/run-NNN` directory. The experiment ran under Linux network namespace isolation (`bwrap --unshare-net`) with local artifact paths. An independent socket probe to `huggingface.co:443` failed with `OSError: [Errno 101] Network is unreachable`. Conversion logs showed no outbound network request. These checks establish network denial for the tested process; model and PDF setup downloads occurred earlier from approved sources.

## Corpus and frozen ground truth

All four PDFs are under ignored `artifacts/phase4b/run-001/papers/`; total 30 pages, below the 34-page cap.

| PDF | Edition | Expected / actual pages | SHA-256 |
|---|---|---:|---|
| U-Net | arXiv `1505.04597v1` | 8 / 8 | `a3172b2124f38e260dc2c7ed968d87c31bc94dbc19a42a7ab3dcbd7534319c44` |
| ResNet | CVPR 2016 open-access edition | 9 / 9 | `51b5de45eb0b558b19c3affe49503cff50cb170a32de602983d6e2ec286942a7` |
| Docling technical report | arXiv `2408.09869v5` | 9 / 9 | `82dd470712ce8389f19f20eb9330475e2166a281f8c7990a9f1d0763d73b4d22` |
| Synthetic control | `synthetic-control-v1` | 4 / 4 | `76eb8b80a100eff84e02816e03b330de06b41431fffde2a2d37f0977233dbb94` |

Sources: [U-Net PDF](https://arxiv.org/pdf/1505.04597v1), [ResNet CVPR PDF](https://openaccess.thecvf.com/content_cvpr_2016/papers/He_Deep_Residual_Learning_CVPR_2016_paper.pdf), [Docling report PDF](https://arxiv.org/pdf/2408.09869v5). The corpus supplies native text, vector and raster figures, multi-panel figures, tables and captions. The synthetic fixture adds a ruled table, two-panel vector chart, raster-only text, rotated and cropped page, and blank page. It does not add a second independently known table or ten complete manual caption pairs.

The frozen [`ground_truth.json`](../experiments/phase4b/ground_truth.json) was written before Docling evaluation and left unchanged. It has 20 synthetic passages, 10 ordered pairs, 10 intended section associations, one synthetic table with 6 explicit cells, four table targets, seven listed figure targets despite a six-figure acceptance denominator, and a count of 10 caption associations without ten manually enumerated caption pairs. Consequently, table cell accuracy across 20 cells and full figure/caption denominators cannot be independently scored; this is a corpus/manifest coverage limitation, not a passing result.

## Results (original frozen-v1 evaluation; updated by the closeout addendum below)

### B1 — Text and structure

| Metric | PyMuPDF baseline | Docling | Target / result |
|---|---:|---:|---|
| Synthetic passage fidelity | 20/20 | 20/20 | ≥19/20 — pass |
| Synthetic reading-order pairs | 10/10 | 10/10 | ≥9/10 — pass |
| Synthetic section association | 10/10 by controlled grouping/order | 0/10 explicit Docling section headings for the expected labels | ≥9/10 — Docling fail |
| Critical synthetic values and units | 20/20 | 20/20 | 100% — pass |
| Synthetic paper/page attribution | 20/20 | 20/20 | 100% — pass |

Passages were evaluated with only whitespace/line-break normalization against frozen exact strings. Docling retained the expected reading sequence within grouped paragraph items. It did not emit the fixture’s “Section: Methods” and “Section: Results” as section-header objects; it merged “Section: Methods” into a body paragraph and emitted one unrelated synthetic title as a header. Thus expected section associations cannot be treated as met by parser structure alone. Across born-digital papers, exact passage scoring was not fully enumerated; raw output and unchanged baseline are preserved. Critical-value preservation in real papers has at least one observed baseline weakness: the ResNet page-numbered PyMuPDF baseline and Docling text both omit the visually important `28.6%` value; Docling also drops “ResNet-152” as a single exact token although pieces remain elsewhere. The overall critical-value 100% criterion is therefore not established.

### B2 — Tables and figures

- Docling emitted 15 table objects (control 1, Docling report 3, ResNet 9, U-Net 2), all with distinct page/bbox tuples; target four, so raw detections include likely spurious objects. Four known table targets exist in the manifest, but only the synthetic table has explicit expected cell values (6 cells). Its six values/header flags were recovered correctly; this does not satisfy or score the 20-cell gate.
- Docling emitted 19 picture objects (2 control, 5 Docling report, 8 ResNet, 4 U-Net). The visual manifest lists seven figure examples yet defines a six-item denominator and lacks full machine-checkable crop/caption expectations. Detection and readable-crop percentages are unscorable under the frozen ground truth; do not read aggregate object counts as a pass.
- The synthetic table and vector-panel crops rendered at 200 DPI. Its table crop is 840×273 pixels. However, the detected table region `[58.337, 158.936, 360.591, 256.955]` points differs from the known `[60,160,360,256]` boundaries by up to 1.66 points (over one point), so the strict synthetic coordinate tolerance fails. TableFormer also warned that 1 of 188 PDF cells could not be matched to the predicted 8×9 grid and was dropped in the ResNet paper.
- No invented-caption rate can be substantiated without ten frozen expected associations and a complete manual review. Captions are retained as text items where emitted; no caption associations are automatically promoted as verified.

### B3 — Provenance and edge cases

- Synthetic paper IDs, SHA-256 document fingerprints, one-based page attribution, and stable evidence IDs matched across cold/warm identical runs for all four PDFs. Normalized evidence IDs were unique within each run.
- The synthetic rotated/cropped page stored page 3, cropbox `[36,36,576,756]` points and rotation 90°. The known marker maps to the correct source page, but the bounding-box conversion places its vertical span at about 55–66 pt while the source marker lies near the lower portion of the unrotated cropped page; coordinate correspondence therefore requires further audit. It is not claimed as a full B3 pass.
- The deliberately blank fourth page remains present in the source and baseline page list with empty text; Docling emitted no page evidence on it. Raster-only page 2 is empty in baseline text extraction; with OCR on, Docling emitted exactly `Raster-only known phrase` on page 2. Malformed-byte rejection was exercised by an offline test, not as a parser run in the main corpus. Unsupported-content behavior was not independently tested.
- A strict synthetic crop-boundary pixel comparison was not automated. Crop dimensions and source coordinates are preserved, but the one-point region tolerance failure above blocks full B3 acceptance. No incomplete/failed conversion occurred in the final baseline; early partial runs remain preserved.

### B4 — Performance and OCR

The primary run was `run-005`, one converter initialized once and reused for cold then warm passes. Timing below reports conversion separately from full-page 200-DPI rendering and JSON serialization; weighted native-PDF speed excludes the four-page synthetic control.

| Paper | Pages | Cold conversion | Warm conversion | Warm seconds/page | Warm render | Warm serialization |
|---|---:|---:|---:|---:|---:|---:|
| Docling report | 9 | 7.963 s | 7.792 s | 0.866 | 0.282 s | 0.040 s |
| ResNet CVPR | 9 | 16.127 s | 15.779 s | 1.753 | 0.115 s | 0.042 s |
| U-Net | 8 | 6.789 s | 6.877 s | 0.860 | 0.086 s | 0.013 s |
| Native total | 26 | 30.879 s | 30.448 s | **1.171 average** | 0.484 s | 0.095 s |

Warm CPU target ≤5 seconds/page: met. The maximum sampled parser process-tree RSS was 2,446,352,384 bytes (2.28 GiB), below 6 GiB. RSS was sampled every 100 ms via psutil across the parent and recursive children; short-lived peaks may be missed. Available host RAM was about 11 GiB at the initial inspection. No resource exhaustion occurred. Total elapsed primary run was 81.996 s including initialization, cold/warm conversion, rendering, serialization, and Python overhead.

Limited OCR comparison used RapidOCR 3.10.1 / ONNX Runtime 1.32.0 (`run-006` for ResNet, `run-007` for synthetic). The synthetic known raster phrase was recovered exactly (3/3 alphabetic words) on page 2 with correct source attribution; native page 1 text remained present. On born-digital ResNet, enabling OCR changed the text set by only nine alphabetic tokens and did not recover tokens absent from the OCR-off result; no material numeric improvement occurred. The OCR-on output has the same duplicate text-item count as the OCR-off result (201 repeated strings, primarily segmented text), so the comparison does not establish the 90% born-digital recovery gate. Critical ResNet `28.6%` remained absent. OCR is useful for the synthetic raster page but should remain optional and separately marked in evidence state.

Offline evidence: the conversion and OCR runs used `bwrap --unshare-net`; a separate network socket probe failed with `Network is unreachable`. The experiment used `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, and local model artifacts. No external inference was made.

## Tests, files and reproducibility

- Dedicated offline tests: `bwrap --unshare-net ... experiments/phase4b/.venv/bin/python -m pytest -q experiments/phase4b/tests/test_normalization.py` → **10 passed**, one pytest cache warning because the isolation run mounts source read-only.
- Backend locked suite: `bwrap --unshare-net ... backend/.venv/bin/python -m pytest -q -p no:cacheprovider backend/tests` → **502 passed, 175 subtests passed**, one pre-existing Starlette/httpx deprecation warning, exit 0. An initial `uv run` attempt failed because the shared uv cache is read-only in the network sandbox; executing the existing backend venv directly avoided any sync or manifest change.
- Added tracked-intent files: `experiments/phase4b/pyproject.toml`, `uv.lock`, `make_fixture.py`, `ground_truth.json`, `run_phase4b.py`, `tests/test_normalization.py`, and this report. No production source or manifest changed. All PDFs, model files, raw Docling JSON, baseline JSON, normalized evidence, crops and measurements are under Git-ignored `artifacts/phase4b/` in distinct run directories. Early failed/partial run directories were retained. No credentials or `.env` were read.
- The baseline and Docling JSON, normalized outputs, crops and measurement summaries in `run-005` are reusable inputs for Phase 4C after independent ground-truth correction. OCR comparison outputs are in `run-006` and `run-007`. Synthetic fixture can be regenerated with `experiments/phase4b/.venv/bin/python experiments/phase4b/make_fixture.py <output.pdf>`; do not overwrite frozen run artifacts.

## Risks, disposition and next step

- PyMuPDF is licensed under AGPL-3.0 or a commercial license. Its inclusion/redistribution in a proprietary backend requires a deliberate license review and potentially a commercial license ([PyMuPDF licensing](https://pymupdf.io/licensing)). The experiment and public PDFs/models also retain their respective licenses; model-weight licenses are separate from package licenses. RapidOCR asset license provenance remains to be recorded before redistribution.
- Coordinate normalization for rotated/cropped pages and some table boxes needs a source-geometry regression with tighter visual assertions. Docling paragraph grouping and section detection need separate evaluation. TableFormer produced at least one dropped-cell warning. PDF native text itself can omit scientifically important values, so PyMuPDF alone is not a sufficient truth oracle.
- Recommend keeping PyMuPDF as an original-source renderer and baseline behind an explicit provenance/license boundary; evaluate Docling output as a candidate structure layer only. Require application-owned identity, source page and coordinate validation, explicit partial/failure states, and OCR-origin labels before any later integration. CPU-only operation is feasible on this machine; GPU remains untested.
- The approved experiment plan needs a ground-truth repair before any acceptance retest: manually freeze 20 meaningful table cells across four verified tables, exactly six figures and ten caption pairs, a second independently scored table layout if required, and explicit synthetic coordinate/crop expectations (including rotated/cropped mappings). Preserve these new targets as a new version; do not rewrite this report’s frozen manifest or outputs.

No production ingestion work or Phase 4C work was started.

## Phase 4B.2 targeted engineering closeout (2026-12-09)

**Engineering closeout: accepted as a bounded harness correction. Experimental disposition remains `PARTIAL_FEASIBILITY_SUCCESS`.** No model conversion was rerun. The corrected manifest is retrospective and not blind; its expectations were prepared from local source PDFs and control geometry, then compared with saved run-005 JSON.

**Interpretation limitation:** the corrected evaluation is exploratory, not a rigorous independent accuracy benchmark. Table and figure detection are scored by page-level matching, not unique source-object matching; table-cell scoring can select cells from different tables on the same page. Caption scoring does not uniquely establish the target object and does not independently measure the invented-caption rate. Missing artifact files can silently reduce evaluator denominators. Section-marker scoring checks text/order association, not structural section verification. Saved replay associates PDFs by filename and does not verify the expected document fingerprint before scoring. These limitations qualify the historical and corrected scores below; the reported numerators and denominators are retained without upgrade or replacement.

### Saved artifact map

The requested files are present. The three OCR run roots were not moved or rewritten.

| Run | Measurements | Raw Docling JSON | Existing PyMuPDF baseline JSON | Existing normalized JSON | Crops |
|---|---|---|---|---|---|
| 005, native CPU corpus | [`artifacts/phase4b/run-005/measurements/summary.json`](../artifacts/phase4b/run-005/measurements/summary.json) | `artifacts/phase4b/run-005/{cold,warm}/raw/{control-synthetic,unet-v1,resnet-cvpr2016,docling-techreport-v5}.docling.json` | Same directories and paper stems with `.pymupdf.json` | `artifacts/phase4b/run-005/{cold,warm}/normalized/{control-synthetic,unet-v1,resnet-cvpr2016,docling-techreport-v5}.json` | `artifacts/phase4b/run-005/{cold,warm}/crops/` (34 files per pass) |
| 006, OCR ResNet | [`artifacts/phase4b/run-006/measurements/summary.json`](../artifacts/phase4b/run-006/measurements/summary.json) | `artifacts/phase4b/run-006/{cold,warm}/raw/resnet-cvpr2016.docling.json` | `artifacts/phase4b/run-006/{cold,warm}/raw/resnet-cvpr2016.pymupdf.json` | `artifacts/phase4b/run-006/{cold,warm}/normalized/resnet-cvpr2016.json` | `artifacts/phase4b/run-006/{cold,warm}/crops/` (18 files per pass) |
| 007, OCR synthetic control | [`artifacts/phase4b/run-007/measurements/summary.json`](../artifacts/phase4b/run-007/measurements/summary.json) | `artifacts/phase4b/run-007/{cold,warm}/raw/control-synthetic.docling.json` | `artifacts/phase4b/run-007/{cold,warm}/raw/control-synthetic.pymupdf.json` | `artifacts/phase4b/run-007/{cold,warm}/normalized/control-synthetic.json` | `artifacts/phase4b/run-007/{cold,warm}/crops/` (3 files per pass) |

For example, the warm ResNet figure crop from run-005 is [`artifacts/phase4b/run-005/warm/crops/resnet-cvpr2016:p2:picture1:fc73bb364380.png`](../artifacts/phase4b/run-005/warm/crops/resnet-cvpr2016:p2:picture1:fc73bb364380.png). All artifacts are Git-ignored. To print the exact local inventory:

```bash
find artifacts/phase4b/run-005 artifacts/phase4b/run-006 artifacts/phase4b/run-007 \
  -type f \( -name 'summary.json' -o -name '*.docling.json' -o -name '*.pymupdf.json' \
  -o -path '*/normalized/*.json' -o -path '*/crops/*.png' \) -print
```

The corrected manifest is [`experiments/phase4b/ground_truth_v2.json`](../experiments/phase4b/ground_truth_v2.json); original `ground_truth.json` remains unchanged (SHA-256 `7f47d9fab00997145252d591ef0606cd6b9b6c3f07c0c236bb380487884909c8`). The saved-output evaluator is [`experiments/phase4b/evaluate_saved.py`](../experiments/phase4b/evaluate_saved.py). Replaying run-005 raw outputs through the corrected normalizer wrote four JSON files and crops to `artifacts/phase4b/evaluation-v2/run-005-normalized-r4/warm/{normalized,crops}/`; no historical run directory was overwritten. Its score output is [`artifacts/phase4b/evaluation-v2/run-005-evaluation-final.json`](../artifacts/phase4b/evaluation-v2/run-005-evaluation-final.json). Earlier interim evaluation files in `evaluation-v2` are preserved but superseded by the `*-final.json` output.

### Confirmed defects and corrections

1. **Page geometry and crop rendering.** Raw Docling JSON stores PDF provenance with `coord_origin: BOTTOMLEFT`. Its page boxes are display-oriented: the rotated fixture page is 720×540, while PyMuPDF’s unrotated cropped page is 540×720. The original conversion subtracted the Docling display height and derotated; it did not add a crop-box offset. That sequence maps Docling display coordinates into PyMuPDF crop-local coordinates. PyMuPDF’s derotation matrix already returns crop-local coordinates, so adding `cropbox_position` would double-shift coordinates. PyMuPDF `get_pixmap(clip=...)`, however, interprets its clip in the rotated view when a page has rotation. The old renderer passed crop-local unrotated coordinates directly as the clip, which can select the wrong region on rotated pages.

   The corrected normalizer explicitly converts both TopLeft and BottomLeft origins, derotates to zero-origin crop-local unrotated coordinates, rejects nonfinite, inverted and out-of-page rectangles, and retains raw Docling bbox and display bbox separately. `render_region` maps the validated crop-local rectangle through `page.rotation_matrix` before passing the clip to PyMuPDF. Synthetic round-trip and pixel tests verify the affine mapping and rendered pixels. A nonzero crop-box origin is recorded in page metadata but is not added to the render coordinates.

   On the rotated marker, the transformation tests recover the original synthetic rectangle to under 0.05 pt. The normalized Docling bbox is `[36,55.384,230.748,66.484]`; the source text bbox measured from the original PDF words is approximately `[36,51.1,208.08,67.588]`. The remaining maximum error is about 22.67 pt in the right edge. This is a Docling layout-box estimation error, not the corrected coordinate transform. This supersedes the earlier B3 paragraph above that interpreted the y-range alone as a page mapping error: the affine mapping is consistent with PyMuPDF crop-local coordinates; the remaining discrepancy is the model bbox estimate. For the synthetic table, Docling predicts `[58.337,158.936,360.591,256.955]` against source rectangle `[60,160,360,256]`; maximum edge error is 1.66 pt. At 200 DPI, actual crop dimensions are 840×273 px versus 834×268 px for the expected geometry. The two-pixel crop-boundary requirement is therefore not met. No bbox was adjusted to fit the target.

2. **Evidence state and provenance.** Previously, an item with text but no usable page region could be marked complete. Now `complete` requires at least one finite, ordered, resolvable, in-bounds provenance region; text with missing provenance is `partial`, and a region object with missing bbox or page is retained as invalid and partial rather than dropped. Empty layout objects from Docling’s text/table/picture collections also remain represented as partial/failed records. A test calls `normalize` with actual item-like objects for missing region and missing bbox cases.

3. **Caption links.** The normalizer stores Docling’s explicit `captions` and `references` refs, resolves caption refs only to items present in the same document, and exposes unresolved refs. It does not treat generic `children` (which include axis labels, panel labels and other content) as caption relationships. On the saved source output, Docling’s explicit refs support 9/10 manually source-reviewed relationships; the synthetic vector panels have no Docling caption ref and are the missed relationship. No relationship is fabricated.

4. **Output protection.** New parser runs must target an empty directory under `artifacts/phase4b/`; a nonempty run directory and pre-existing crop target raise before overwrite. The saved-output replay has the same nonempty output-directory guard. Tests verify the sentinel remains intact.

5. **Ground truth.** `ground_truth_v2.json` corrects the control passage 10 section to Methods, has six figure targets, ten explicit caption relationships and five source-reviewed table cells per each of four tables. It contains 44 exact, page-anchored passages: 20 control and 24 real-paper passages; ten reading-order pairs; twenty control section-marker associations; nine selected scientific values/units; four table targets and six figure targets. The source values, locations, labels and captions were checked against the local original PDFs, not inferred from Docling output. These annotations are retrospective because the original parser outputs had already been inspected. This repairs the previous passage strings that did not match source editions, but it does not provide an independent blind acceptance trial.

   **Historical correction:** the 4B.1 report said the ResNet paper’s value `28.6%` was omitted. The original CVPR PDF does not contain `28.6%`; it says “28% relative improvement” and reports `3.57%` error. The 4B.1 `28.6%` statement was a report error, not a parser omission. The corrected nine-value source sample (including those two ResNet values) is 9/9 in both saved Docling and baseline output.

### Original versus corrected evaluation

The first evaluation remains the original frozen-v1 record: 20/20 synthetic passages, 10/10 controlled reading-order pairs and 20/20 synthetic critical values in Docling; B2 and several B3 denominators were not scoreable. The corrected retrospective evaluation uses run-005’s saved warm JSON and a new manifest:

| Metric | Corrected saved-output result | Gate / disposition |
|---|---:|---|
| Exact passage anchors, PyMuPDF baseline | 44/44 | Descriptive; baseline |
| Exact passage anchors, Docling | 42/44 (control 20/20; U-Net 8/8; ResNet 7/8; Docling report 7/8) | Original synthetic ≥19/20 passes; real-paper coverage still small and retrospective |
| Page attribution for those exact anchors, Docling | 42/44 | The two missed anchors also cannot pass attribution |
| Controlled reading-order pairs | 10/10 | Passes selected pair gate; retrospective sample |
| Control section-marker association by text/order | 20/20 | Exact marker is present, but Docling labels those two marker items `text`, not `section_header`; structural heading detection is 0/2 |
| Selected critical values / units | 9/9 in both parsers | Passes this small retrospective sample only; not an exhaustive scientific-value audit |
| Target table detection | 4/4 | Passes these four source targets |
| Source-anchored table cell/header associations | 16/20 | **Fails** ≥19/20. On U-Net page 6, row/rank and numeric values merge across cells (`1. 2.`, `0.000005 0.000353`) or shift to an adjacent row. |
| Target figure detection | 6/6 | Passes selected six targets |
| Figure crop files and manual visual review | 6/6 | Crops contain the complete selected figures, including multi-panel U-Net figures, the residual block and Docling pipeline diagram |
| Explicit expected caption references | 9/10 | Passes ≥9/10. One control figure relation is absent from Docling’s `captions` refs. Invented links: zero. |
| Rotated/cropped coordinate max error | ~22.67 pt on model bbox after correct affine map | **Fails** 1 pt geometry tolerance due to layout bbox estimate |
| Synthetic table bounding-box max edge error | 1.66 pt; crop edges differ by up to about 5–6 px at 200 DPI | **Fails** 1 pt / 2 px tolerances due to layout bbox estimate |
| Normalized provenance state on saved corpus replay | 1,356/1,356 evidence objects have valid provenance and complete state; 1,356/1,356 evidence IDs are unique | Descriptive for this corpus; missing-provenance fail-closed cases are exercised by tests |

The selected figure crops were visually opened and checked. Crop-file existence is not used as a substitute for the geometry tolerance result. The full text/cell/figure denominators remain retrospective and do not establish generalization. OCR outcomes and performance from Phase 4B.1 remain unchanged; this closeout did not rerun OCR or conversion.

### Regression and suite verification

- Dedicated suite, offline: `bwrap --unshare-net --ro-bind / / --dev-bind /dev /dev --proc /proc --bind "$PWD/artifacts/phase4b/tmp" /tmp --chdir "$PWD" -- experiments/phase4b/.venv/bin/python -m pytest -q -p no:cacheprovider experiments/phase4b/tests/test_normalization.py` → **17 passed**, exit 0, no warnings.
- Backend suite, offline using the existing installed venv: `bwrap --unshare-net --ro-bind / / --dev-bind /dev /dev --proc /proc --bind "$PWD/artifacts/phase4b/tmp" /tmp --chdir "$PWD" -- backend/.venv/bin/python -m pytest -q -p no:cacheprovider backend/tests` → **502 passed, 175 subtests passed**, one pre-existing Starlette/httpx deprecation warning, exit 0.
- Saved replay: `replay_saved.py --input-run artifacts/phase4b/run-005 --output-run artifacts/phase4b/evaluation-v2/run-005-normalized-r4` → 4 documents replayed, no model initialization or external network. Corrected evaluator: `evaluate_saved.py --run artifacts/phase4b/run-005 --output artifacts/phase4b/evaluation-v2/run-005-evaluation-final.json` → completed successfully.
- No production backend code/manifests/locks changed; no Git metadata changed; no historical run files, V1 files, PDFs or model artifacts were changed. V1 remains read-only.

### Closeout inventory and disposition

New experimental files are `experiments/phase4b/ground_truth_v2.json`, `evaluate_saved.py`, `replay_saved.py`, the corrected `run_phase4b.py`, and the expanded `tests/test_normalization.py`. `make_fixture.py` was adjusted so passage 10 stays under Methods in future fixtures; the original fixture PDF in run-001 remains untouched. The original v1 ground truth and original run artifacts remain in place. This report is the only documentation file updated.

Evidence suitable to carry forward after independent review: original PDF hashes; run-005 raw Docling and unchanged PyMuPDF page text; corrected normalized replay r4; source-reviewed v2 manifest; explicit caption refs; full original-source 200-DPI crops; and the evaluation JSON with per-item denominators and failure details. The U-Net table row merges and source bbox mismatches should remain visible in any later evidence design. Section labels must not be treated as verified solely because heading text precedes a passage.

Disposition remains `PARTIAL_FEASIBILITY_SUCCESS`: CPU local conversion remains practically feasible, but the corrected table cell gate and coordinate tolerances fail, and the ground truth is retrospective. Keep Docling as a candidate structure layer and PyMuPDF as original-source text/rendering support behind a license review. Require application-owned identity, page and crop mapping validation, explicit incomplete state, and caption refs validated from source before integration. No Phase 4C work was started.
