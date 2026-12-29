# Phase 6C.5c.1 runtime provisioning report

## Outcome

P12–P14 resolved the local embedding runtime blocker. A separate CUDA worker environment was provisioned outside the repository, and the existing ScholarLens worker adapter successfully loaded the approved cached Qwen model and embedded synthetic text and image inputs. No corpus PDF was extracted, no benchmark index was built, and no pilot or provider inference ran.

## Baseline and preservation

Read-only Git inspection found branch `feat/v2-phase6c-research-synthesis` at `b47f943a9617238a5800e20c062e7f355e0909cd`, with the expected commit message. The only working-tree item before documentation changes was the intentionally untracked `evaluation/phase6c5/` directory. The frozen benchmark validated successfully with the authoritative fingerprints and expected inventory. Its files were not modified.

The pre-existing backend environment remains on `torch==2.9.1+cpu` and `torchvision==0.24.1+cpu`, with `torch.version.cuda is None` and CUDA unavailable to that environment. `backend/pyproject.toml` and `backend/uv.lock` were not edited; their current SHA-256 fingerprints are `6de639e2baa9698e6240660aabf25373c83351f2b32cf481214840a878909abe` and `b806d19b82c6f304f2e59f45015d9ce7d5a77e77670775e4eee8fed04bb38e6f` respectively. Historical application databases and all benchmark assets remain untouched.

## Worker architecture

`QwenEmbeddingAdapter` already launches `qwen_worker.py` as a subprocess using `QwenRuntimeConfig.python_executable`. It sends bounded JSON-lines requests over stdin and receives initialization/runtime metadata and vectors over stdout; stderr is collected separately. Initialization validates the pinned local snapshot file set and model weight digest before creating the model. The worker uses `local_files_only=True`, `trust_remote_code=False`, explicit CUDA placement, NF4 double quantization, SDPA, and validates quantized module counts and parameter placement. Adapter-side validation checks output identity, vector length, finite values, and normalization; close/timeout paths terminate the worker and its process group.

No interpreter-selection extension was needed. The existing explicit interpreter field and worker process boundary support a separate environment. A local launcher sets `USE_HUB_KERNELS=NO` then execs the dedicated environment's Python. This was necessary because Transformers 5.27.0 enables Hub kernels by default and the first adapter initialization failed offline while looking for uncached `kernels-community/activation` version 2. The launcher disables only this optional remote Hub kernel path; the adapter's offline flags and `trust_remote_code=False` remain in force. The successful run used the model's local Transformers/PyTorch implementation and the approved NF4 quantization path.

## GPU and package compatibility

Host inspection reported Linux x86-64, Python 3.11.16, glibc 2.44, NVIDIA driver 620.85.02, and an NVIDIA GeForce RTX 4050 Laptop GPU with compute capability 8.9. The GPU has 6,141 MiB total memory. `nvidia-smi` reported 4,715 MiB free before the smoke test and 4,782 MiB free after worker shutdown; these are point-in-time observations, not peak measurements.

PyTorch's official previous-version matrix provides Torch 2.9.1 and torchvision 0.24.1 CUDA 12.8 wheels. The official bitsandbytes installation matrix supports NF4 on NVIDIA compute capability 6.0+ and publishes CUDA 12.8 Linux x86-64 binaries for sm89; release 0.51.0 requires PyTorch 2.6+. NVIDIA's driver compatibility guidance covers CUDA 12.x on drivers at or above 525 and notes backward compatibility on newer drivers. The observed driver therefore supports this CUDA 12.8 runtime without installing a system CUDA toolkit or changing system packages. Sources: [PyTorch previous versions](https://pytorch.org/get-started/previous-versions/), [bitsandbytes installation](https://huggingface.co/docs/bitsandbytes/installation), [bitsandbytes 0.51.0 release](https://github.com/bitsandbytes-foundation/bitsandbytes/releases/tag/0.51.0), and [NVIDIA CUDA minor-version compatibility](https://docs.nvidia.com/deploy/cuda-compatibility/620/minor-version-compatibility.html).

The dedicated environment is `/home/mash/.local/share/scholarlens/embedding-worker/venv`. It was created with Python 3.11.16. Provisioning commands were:

```bash
uv venv --python /home/mash/.local/bin/python3.11 \
  /home/mash/.local/share/scholarlens/embedding-worker/venv

uv pip install \
  --python /home/mash/.local/share/scholarlens/embedding-worker/venv/bin/python \
  torch==2.9.1 torchvision==0.24.1 \
  --index-url https://download.pytorch.org/whl/cu128

uv pip install \
  --python /home/mash/.local/share/scholarlens/embedding-worker/venv/bin/python \
  --index-url https://pypi.org/simple \
  transformers==5.27.0 accelerate==1.16.0 bitsandbytes==0.51.0 \
  qwen-vl-utils==0.0.14 safetensors==0.8.0 huggingface-hub==2.6.0

uv pip check \
  --python /home/mash/.local/share/scholarlens/embedding-worker/venv/bin/python
```

Resolved Torch packages are `2.9.1+cu128` and `0.24.1+cu128`. The worker reports Transformers 5.27.0, accelerate 1.16.0, bitsandbytes 0.51.0, qwen-vl-utils 0.0.14, NumPy 2.4.6, Pillow 13.0.0, safetensors 0.8.0, and huggingface-hub 2.6.0. `uv pip check` checked 66 packages and reported all compatible. An exact package inventory is stored locally at `/home/mash/.local/share/scholarlens/embedding-worker/requirements.lock.txt`; no credentials or model weights are included in it.

The current launcher is `/home/mash/.local/share/scholarlens/embedding-worker/python-worker`. It exports `USE_HUB_KERNELS=NO` and execs the venv Python. CUDA and worker package diagnostics passed. The `bitsandbytes` diagnostic reported CUDA 12.8 and highest compute capability 8.9, then `SUCCESS!`.

## Model and worker smoke test

The actual ScholarLens adapter was invoked from the unchanged backend environment, with `python_executable` set to the worker launcher and the model path set to the locally cached revision `9f2f7e710d6d81056aa5c0a4f04764fec6bb7bda`. No Hugging Face model download occurred. The worker verified `model.safetensors` against the approved SHA-256 `c73fa9caeddeb3ff831d46c085a7a5708343248ca777e90f2d486964464509c1` and checked hashes for all required snapshot files.

Runtime manifest: `qwen3_vl`, hidden size 2,048, CUDA placement `cuda:0`, bfloat16 compute, `bnb-nf4-double`, SDPA, right padding, 300 quantized linear modules, zero ordinary linear modules, no truncation, and `last_attention_mask_1_fp32_l2` pooling. Model ID and revision match source defaults.

One batch contained synthetic text-only, image-only, and combined text/image inputs. A separate synthetic retrieval query was embedded. All four vectors had dimension 2,048, finite components, and L2 norms within about `7.1e-8` of 1. The runtime configuration identities for `canonical-v1` and `canonical-text-only-v1` were distinct while their underlying model/runtime/device/quantization/dimension/normalization settings matched.

Measured wall durations from the successful adapter call:

| Operation | Duration |
|---|---:|
| Worker/model initialization | 8.595 s |
| Three-input text/image batch | 2.965 s |
| Query embedding | 0.044 s |
| Complete smoke process | 12.881 s |

The first initialization attempt failed safely in offline mode because the optional Hub activation kernel was uncached; no model was loaded on that attempt. The supported `USE_HUB_KERNELS=NO` launcher resolved the failure. No warning was emitted in the successful result. Worker context exit completed cleanly. Peak host/GPU memory was not instrumented; only the point-in-time `nvidia-smi` observations above are reported.

A follow-up adapter run sampled the live worker at one point after initialization: worker RSS was 1,698,776 kB, and `nvidia-smi` reported 2,573 MiB used / 3,242 MiB free. The worker stderr buffer was empty. This is a single sample during a query, not a measured peak.

## Regression and inventory

No source-code changes were needed. The only tracked modifications are this report and the Phase 6 architecture record. Outside the repository, the new local artifacts are the dedicated venv, its exact package inventory, and the local launcher. No Task 2 evaluation database, workspace, extraction snapshot, index, or preparation manifest was created.

Commands and results:

```bash
uv run --project backend --no-sync pytest -q backend/tests/test_local_embedding.py
# 24 passed in 3.18s

uv run --project backend --no-sync python -m compileall -q \
  backend/src/scholarlens/embedding/qwen.py \
  backend/src/scholarlens/embedding/qwen_worker.py \
  backend/tests/test_local_embedding.py

git diff --check
```

The focused test command passed. Syntax compilation and `git diff --check` passed. The full backend regression was not run because production code and worker behavior were unchanged; the test result is specific to the focused embedding module, not a new full-suite result.

## Readiness

The CUDA embedding runtime blocker is resolved. The original Phase 6C.5c.1 Task 2 may resume with its mandatory P02 preparation smoke test using the recorded worker interpreter and local launcher. This report does not establish P02 extraction, dual-index readiness, corpus preparation, case routing, or Phase 6C.5c.2 readiness.
