# Phase 4C.1 — local multimodal embedding feasibility

**Disposition: `PARTIAL_FEASIBILITY_SUCCESS` (2026-12-09).** The pinned local Qwen model ran with CUDA NF4 and completed the frozen 34-object, 12-question retrieval trial. The prespecified Index C balanced configuration passed the stated numeric GPU targets, including 11/12 top-5 successes, 4/4 tables and 4/4 figures; all eight other tested configurations had the same top-five result. The cross-paper question failed in every representation and ranking mode. A bounded Linux CPU NF4 smoke test succeeded, but CPU retrieval performance and Windows/macOS portability remain untested. No production integration or alternative-model trial was performed.

## Scope, provenance and frozen inputs

V2 started from clean `v2` HEAD `d6847f8ffa5494792614674a0756169b57668fd1`. The read-only V1 reference was `62f7e0440727b4b36b0662fc6efe4b79cf8c6f85`. No Git metadata, V1 files, dependencies, model files or production backend code were changed. The only tracked-intent additions are under `experiments/phase4c/` and this report. Inference ran behind `bwrap --unshare-net` with the filesystem read-only outside V2, no remote code, local snapshot paths, offline flags and V2-directed bytecode/cache/temp locations. No Docling conversion or external inference ran.

The [frozen corpus](../experiments/phase4c/corpus_manifest.json) has SHA-256 `1c910321b7c38d50892cdcfcdbb9ff2a3dd8477bff8d1646b5b7beada487e53a`; the [questions and judgments](../experiments/phase4c/questions.json) have SHA-256 `c39a7c88a8f0703f405de1f6ebeb2390bb982ee7db34a95535fbdeb0df9a3eb3`. Both existed before ranking inspection. The corpus hash was checked against the unchanged manifest and historical `run-001/measurements.json` and `run-002/measurements.json`; the prior report omitted one digit, with no artifact mismatch. `freeze.py` verified all four original PDF fingerprints against Phase 4B's corrected manifest, page counts, the 24 exact text anchors, selected table values, and all ten crop fingerprints. The ten selected crops were visually inspected for object completeness; the corrected Phase 4B replay's crop boxes remain model estimates and do not pass its strict geometry gate.

The 34 distinct source objects are 20 real-paper passages, 4 fictional synthetic controls, 4 tables and 6 figures. Captions are associated metadata. Every object retains a stable ID, paper ID, original PDF hash, page, source region, exact text or manually source-checked table/figure description, and visual asset hash where applicable. U-Net page 6 parser cells with merged/shifted values, unverified section labels and inaccurate region boundaries are quarantined. Table values were manually transcribed from source PDFs; **they are not claimed as correct parser output**. Source review corrected the Phase 4B manifest's ResNet mismatch: the 34-layer plain `28.54` and ResNet `25.03` results are **Table 2, PDF page 5**, not Table 1.

**Caption-association defect found in static closeout.** The frozen ResNet Table 2 object `resnet-cvpr2016:p5:table:c99914374aad` has the correct Table 2 crop and manually transcribed values, but its `associated_caption` is the adjacent **Figure 4** training-curve caption. The original PDF labels the table “Table 2. Top-1 error (%, 10-crop testing) on ImageNet validation.” The Phase 4B replay linked the wrong caption, and `freeze.py` copied that association without independently validating its target type. Representation A embeds only the table crop; **B embeds table text plus the wrong Figure 4 caption, and C embeds the table crop plus that same contaminated text**. The frozen manifest, vectors, T03 rankings and denominators remain unchanged. Quarantine this caption relationship from any future production evidence reuse; validate caption type and source-object linkage against the original PDF before creating new embeddings.

| ID | Frozen question target | Required source |
|---|---|---|
| T01 | Synthetic condition A measurement | control p1 table |
| T02 | First EM challenge submission and warping error | U-Net p6 table |
| T03 | 34-layer plain versus residual top-1 error | ResNet p5 Table 2 |
| T04 | M3 Max four-thread backend throughput | Docling p5 table |
| F01 | Segmentation network's copied feature maps | U-Net p2 figure |
| F02 | Mirrored context for tiled segmentation | U-Net p3 figure |
| F03 | Shortcut plus learned residual mapping | ResNet p2 figure |
| F04 | Customizable document conversion pipeline | Docling p3 figure |
| X01 | Feature channels after downsampling | U-Net p4 passage |
| X02 | Evaluated ImageNet network depth | ResNet p1 passage |
| X03 | Model receiving detected table objects | Docling p4 passage |
| C01 | U-Net encoder and ResNet residual information flow | U-Net p4 **and** ResNet p3 passages |

The wording paraphrases source material and includes neighboring architecture, table and pipeline distractors. C01 succeeds only if both narrowly selected passage groups appear: U-Net p4 “The contracting path follows the typical architecture of a convolutional network.” and ResNet p3 “The original function thus becomes F(x)+x.” The U-Net sentence alone does not adequately explain the requested information-flow comparison; potentially relevant U-Net and ResNet figures and other passages are outside the accepted groups. The original C01 failure remains unchanged. Judgments are object-based, not answer-generation or semantic-verification scores.

## Runtime and model identity

The existing V1 Python 3.11.16 environment supplied torch `2.14.0+cu130`, torchvision `0.29.2`, transformers `5.17.0`, accelerate `1.16.0`, bitsandbytes `0.50.2`, qwen-vl-utils `0.0.14` and NumPy `2.4.6`. The exact cached `Qwen/Qwen3-VL-Embedding-2B` revision was `9f2f7e710d6d81056aa5c0a4f04764fec6bb7bda`; the 4,255,140,312-byte `model.safetensors` SHA-256 was `c73fa9caeddeb3ff831d46c085a7a5708343248ca777e90f2d486964464509c1`. Snapshot files resolved locally. No download occurred.

The GPU used an RTX 4050 Laptop GPU, CUDA device 0. `Qwen3VLModel` loaded with 300/300 linear modules as bitsandbytes NF4, double quantization, BF16 compute and SDPA; parameter placement was `cuda:0`. The CPU trial loaded the same 300 modules as NF4 on `cpu` with Float32 compute. Neither path fell back to unquantized weights. The two configured identities include device-specific compute dtype, pixel limit and the pinned model revision. The ranking harness checks **caller-supplied** identities; the saved vectors have no independently stored per-vector identity metadata. Production persistence must bind and validate each vector against its actual configuration, source object and index.

V1's chat template and instruction wording were reused: system instruction, user text/image, `add_generation_prompt=True`, right padding, image patch size 16, last valid attention-mask token pooling, then Float32 L2 normalization. The installed pinned configuration identifies `qwen3_vl`, hidden size 2048, vision patch size 16 and spatial merge size 2. Its processor default permits 1,310,720 image pixels and its tokenizer advertises 262,144 tokens. This trial explicitly retained V1's tighter 524,288-pixel and 8,192-token GPU limits. Unlike V1's `truncation=True`, the harness used **no truncation**, rejected over-limit inputs, and observed a maximum processed length of 582 tokens. This validates the executed mask index and image path for the selected inputs; the cached configuration does not document an embedding-specific pooling recipe, and its declared architecture is `Qwen3VLForConditionalGeneration` while the reused V1 path instantiates `Qwen3VLModel`. Semantic equivalence to an official embedding recipe remains a model-use risk.

## GPU measurements and acceptance

The historical V1 [single-paper benchmark](../../scholarlens/docs/evaluation.md) recorded 11.34 s for 35 chunks plus 15 page images, including Qwen initialization/indexing, with 49.4/44.0 ms query times. It did **not** record peak VRAM. This trial uses different objects and separates initialization from embedding, so times are descriptive rather than a direct speedup comparison.

| Measurement | Observed |
|---|---:|
| GPU model initialization | 6.38 s |
| Shared 24 text objects, six batches of four | 1.79 s total |
| Ten image-only objects (A) | 1.99 s total; 112 ms median/object |
| Ten source-checked text-only visual objects (B) | 0.40 s total; 38 ms median/object |
| Ten image-plus-text objects (C) | 1.41 s total; 126 ms median/object |
| Primary C corpus embedding, shared text plus C | **3.20 s** |
| All three representations, shared text once | **5.59 s** |
| Query encoding, once/question | 33.9 ms median, 93.0 ms maximum |
| Exact NumPy search, 34 objects | 0.16 ms typical, 0.42 ms maximum |
| Peak process-tree RSS | 5.48 GB (5.10 GiB), sampled |
| Torch peak allocated / reserved GPU | 1.73 / 1.81 GB (1.61 / 1.69 GiB) |
| NVIDIA process GPU peak | 1,844 MiB (1.80 GiB), 32 samples at ~200 ms intervals |
| GPU free memory | 4,899 MiB before; 3,314 MiB after model release but before process exit; 4,914 MiB after exit |

All 54 saved corpus vectors and 12 query vectors were checked as finite 2048-dimensional Float32 unit vectors (saved corpus norms 0.99999994–1.00000000). Repeat text cosine was 0.999744, batch-versus-single 0.999689, and repeat image 1.000000. GPU process-memory sampling can miss brief peaks and torch accounting omits non-torch allocations; the sampled NVIDIA peak is the strongest whole-process measure available here.

Each logical index contains the same 24 text vectors plus one visual vector per table/figure. A uses the original crop, B uses manually source-checked text with its associated caption, and C uses both; the ResNet Table 2 caption exception is disclosed above. `R/F/Bal` in the table means raw mixed, modality-filtered and balanced top-5 rank; `>5` means the target was absent from the saved top five. The balanced strategy reserves up to two visual slots and lists text slots first, following V1, which forces selected visual hits below those reserved text slots. No per-question winner was substituted for a complete configuration.

| Question | A: R/F/Bal | B: R/F/Bal | C: R/F/Bal |
|---|---:|---:|---:|
| T01 | 1/1/4 | 1/1/4 | 1/1/4 |
| T02 | 1/1/4 | 1/1/4 | 1/1/4 |
| T03 | 1/1/4 | 1/1/4 | 1/1/4 |
| T04 | 1/1/4 | 1/1/4 | 1/1/4 |
| F01 | 2/1/4 | 1/1/4 | 1/1/4 |
| F02 | 1/1/4 | 1/1/4 | 1/1/4 |
| F03 | 4/1/4 | 1/1/4 | 1/1/4 |
| F04 | 1/1/4 | 1/1/4 | 4/1/4 |
| X01 | 1/1/1 | 1/1/1 | 1/1/1 |
| X02 | 1/1/1 | 1/1/1 | 1/1/1 |
| X03 | 1/1/1 | 1/1/1 | 1/1/1 |
| C01, both required groups | >5/>5/>5 | >5/>5/>5 | >5/>5/>5 |

| Configuration | Top-1 / 12 | Top-5 / 12 | Required groups in top-5 / 13 |
|---|---:|---:|---:|
| A raw / filtered / balanced | 9 / 11 / 3 | 11 / 11 / 11 | 11 / 11 / 11 |
| B raw / filtered / balanced | 11 / 11 / 3 | 11 / 11 / 11 | 11 / 11 / 11 |
| C raw / filtered / balanced | 10 / 11 / 3 | **11 / 11 / 11** | 11 / 11 / 11 |

All **nine** configurations achieved the same 11/12 top-five success: 4/4 table, 4/4 figure and 3/3 single-paper text successes; C01 failed 0/1. Combined image-text superiority was **not demonstrated**. The strict top-1 definition requires every relevant group in one result, so C01 cannot be top-1 by construction. All 540 returned hits (12 questions × 3 indexes × 3 rankings × 5) carried paper/page metadata from frozen source objects; no source ID was invented by the model. This is 100% mechanical attribution within the frozen manifest, not a general production ownership test. Source-object recall is 11/13 required groups (84.6%) at top five.

In the **raw top-five windows** (60 hits per representation), text-versus-visual cosine similarities were: A text `n=45`, median `0.5175`, range `0.3615–0.8004`; A visual `n=15`, median `0.5576`, range `0.4256–0.7082`; B text `n=36`, median `0.5319`, range `0.3712–0.8004`; B visual `n=24`, median `0.5586`, range `0.3848–0.7735`; C text `n=45`, median `0.5175`, range `0.3615–0.8004`; C visual `n=15`, median `0.5536`, range `0.4102–0.7345`. These are selected top-five score distributions, not all 34-object score distributions. The saved run does not contain query vectors or full rankings, so C01 and other exact ranks beyond five are unavailable. V1's earlier text-favoring score gap did not generalize cleanly to this corpus; balancing preserved visual slots but pushed every visual result to rank four when text slots filled.

The primary C balanced configuration met the numeric targets: valid vectors 66/66, repeat cosine ≥0.999, top-five 11/12 (target ≥10), tables 4/4 (≥3), figures 4/4 (≥3), attribution 100% within the manifest, warm query plus search under 500 ms, sampled process VRAM 1.80 GiB (≤3 GiB), and primary corpus embedding 3.20 s (≤60 s). The cross-paper miss and the small retrospective source corpus prevent a broader retrieval-quality claim.

## Bounded CPU smoke test

The CPU trial ran **after** the GPU process exited, in a separate process with `CUDA_VISIBLE_DEVICES=""`, four CPU threads, one short text, one source-checked figure crop, a 262,144-pixel image cap and a separate identity. A parent supervisor sampled process-tree RSS every 200 ms and would send `SIGKILL` on a sampled 10 GiB breach or 300 s elapsed; it first required at least 12 GiB available host RAM. This is sampled supervision, **not a hard resource guarantee**: a short memory peak between polls could be missed. The child exited 0 after 26.30 s wall time. NF4 load took 16.89 s, text embedding 1.14 s and image embedding 6.12 s. Peak sampled tree RSS was 5.85 GB (5.45 GiB); both output norms were approximately 1.00000024. The 300 quantized modules and CPU placement were verified. No Float32-weight fallback occurred. This proves only a bounded Linux CPU load/encode path; full CPU retrieval performance and Windows/macOS compatibility remain untested.

## Licensing, limitations and verification

The pinned model's published Apache-2.0 license was supplied as verified against official pinned Hugging Face metadata in the experiment request; the local snapshot has no cached license/model card, so this run did not independently recheck that remote record. Installed package metadata reports torch with multiple listed permissive licenses, torchvision BSD, transformers/accelerate/qwen-vl-utils Apache-family labels, bitsandbytes MIT and NumPy's composite permissive expression. PyMuPDF is AGPL-3.0 or commercial and remains a redistribution decision for the product. Public source-PDF and crop redistribution terms were not audited here; ignored source artifacts were not committed.

Dedicated isolated offline regression tests: **5 passed**. The existing backend suite, run with its own installed environment under network isolation: **502 passed, 175 subtests passed**, one pre-existing Starlette/httpx warning. `git diff --check` passed. An initial backend test invocation with the Phase 4B interpreter failed at collection because that interpreter did not expose the installed backend package; the corrected existing backend environment passed without installing anything. No model load is required in ordinary backend tests.

Recommendation: provisionally adopt the pinned Qwen model for local embeddings, with CUDA NF4/BF16 and Linux CPU NF4/Float32 as **distinct tested configurations**. Keep combined image-text representation and balanced ranking as tested candidates, not mandatory production policies: all nine top-five scores matched, and balancing imposes a text-first ordering. Phase 5C should evaluate query-aware and paper-aware retrieval, broader cross-paper relevance, source-object and caption validation, independently stored vector identities, full score distributions, uncensored ranks and ownership filters. Official embedding-specific preprocessing/pooling equivalence, full CPU retrieval performance and Windows/macOS compatibility remain unresolved. The current cross-paper failure remains part of the frozen result. Phase 4D desktop packaging feasibility is next. Full saved outputs remain in ignored `artifacts/phase4c/run-001/` and `run-002/`.
