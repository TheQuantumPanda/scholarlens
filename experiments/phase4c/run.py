"""Offline, isolated Qwen embedding feasibility run. Never writes into V1."""

import argparse
import gc
import hashlib
import importlib.metadata as metadata
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import psutil
from PIL import Image

from judge import judge, rank, validate_vector


ROOT = Path(__file__).resolve().parents[2]
SNAPSHOT = Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen3-VL-Embedding-2B/snapshots/9f2f7e710d6d81056aa5c0a4f04764fec6bb7bda"
REVISION = SNAPSHOT.name
MODEL = "Qwen/Qwen3-VL-Embedding-2B"
QUERY_INSTRUCTION = "Retrieve relevant text passages or document page images that answer the query."
DOC_INSTRUCTION = "Represent the user's input."
PACKAGES = ("torch", "torchvision", "transformers", "accelerate", "bitsandbytes", "qwen-vl-utils", "numpy")


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for part in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(part)
    return h.hexdigest()


def load_frozen():
    corpus_path = ROOT / "experiments/phase4c/corpus_manifest.json"
    questions_path = ROOT / "experiments/phase4c/questions.json"
    corpus = json.loads(corpus_path.read_text())
    questions = json.loads(questions_path.read_text())
    assert len(corpus["objects"]) == 34 and len(questions["questions"]) == 12
    ids = {item["id"] for item in corpus["objects"]}
    assert len(ids) == 34
    for name, doc in corpus["documents"].items():
        assert sha(ROOT / doc["source_path"]) == doc["sha256"], name
    for item in corpus["objects"]:
        assert item["document_sha256"] == corpus["documents"][item["source_filename"]]["sha256"]
        if item.get("asset_path"):
            assert sha(ROOT / item["asset_path"]) == item["asset_sha256"]
    for question in questions["questions"]:
        assert all(set(group) <= ids for group in question["required_groups"])
    return corpus, questions, {"corpus": sha(corpus_path), "questions": sha(questions_path)}


class Sampler:
    def __init__(self):
        self.stop = threading.Event()
        self.peak_tree_rss = 0
        self.peak_gpu_mib = 0
        self.gpu_samples = 0
        self.thread = threading.Thread(target=self._loop, daemon=True)

    def _loop(self):
        root = psutil.Process()
        while not self.stop.wait(0.2):
            try:
                children = root.children(recursive=True)
                self.peak_tree_rss = max(self.peak_tree_rss, sum(
                    process.memory_info().rss for process in [root, *children] if process.is_running()))
                result = subprocess.run(
                    ["nvidia-smi", "--query-compute-apps=pid,used_gpu_memory", "--format=csv,noheader,nounits"],
                    capture_output=True, text=True, timeout=2, check=False)
                for line in result.stdout.splitlines():
                    parts = [part.strip() for part in line.split(",")]
                    if len(parts) == 2 and parts[0].isdigit() and int(parts[0]) in {root.pid, *(p.pid for p in children)}:
                        self.peak_gpu_mib = max(self.peak_gpu_mib, int(parts[1]))
                        self.gpu_samples += 1
            except (psutil.Error, ValueError, subprocess.TimeoutExpired):
                pass

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join(timeout=3)


def gpu_free():
    result = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                            capture_output=True, text=True, check=True)
    return int(result.stdout.strip().splitlines()[0])


class Embedder:
    def __init__(self, device, max_pixels):
        import torch
        from transformers import BitsAndBytesConfig
        from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLModel
        from transformers.models.qwen3_vl.processing_qwen3_vl import Qwen3VLProcessor
        from bitsandbytes.nn import Linear4bit

        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable; refusing fallback")
        if device == "cpu" and torch.cuda.is_available():
            raise RuntimeError("CPU trial requires CUDA to be hidden")
        if not SNAPSHOT.is_dir() or not (SNAPSHOT / "model.safetensors").is_file():
            raise RuntimeError("Pinned local snapshot missing")
        self.device = device
        self.max_pixels = max_pixels
        self.identity = f"{MODEL}@{REVISION}|bnb-nf4-double|compute={'bf16' if device == 'cuda' else 'float32'}|sdpa|pixels={max_pixels}|length=8192|last-valid-l2-2048"
        self.processor = Qwen3VLProcessor.from_pretrained(
            str(SNAPSHOT), local_files_only=True, trust_remote_code=False, padding_side="right")
        config = BitsAndBytesConfig(load_in_4bit=True,
                                    bnb_4bit_compute_dtype=torch.bfloat16 if device == "cuda" else torch.float32,
                                    bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True)
        self.model = Qwen3VLModel.from_pretrained(
            str(SNAPSHOT), local_files_only=True, trust_remote_code=False,
            quantization_config=config, device_map={"": 0 if device == "cuda" else "cpu"},
            attn_implementation="sdpa")
        self.model.eval()
        self.coverage = {"quantized_linear_modules": sum(isinstance(m, Linear4bit) for m in self.model.modules()),
                         "ordinary_linear_modules": sum(isinstance(m, torch.nn.Linear) and not isinstance(m, Linear4bit) for m in self.model.modules())}
        if not self.model.is_loaded_in_4bit or self.coverage["quantized_linear_modules"] == 0:
            raise RuntimeError("NF4 quantization was not applied")
        devices = {str(p.device) for p in self.model.parameters()}
        if not all(d.startswith(device) for d in devices):
            raise RuntimeError(f"Unexpected device placement: {devices}")
        self.placement = sorted(devices)
        self.config_type = self.model.config.model_type
        self.config_hidden = self.model.config.text_config.hidden_size
        if self.config_hidden != 2048:
            raise RuntimeError("Unexpected model output dimensions")
        self.preprocessing = {"chat_template": "system instruction and user content, add_generation_prompt=True",
                              "padding_side": self.processor.tokenizer.padding_side,
                              "image_patch_size": 16, "max_pixels": max_pixels,
                              "max_length": 8192, "truncation": False,
                              "pooling": "last attention-mask 1; Float32 L2 normalization"}
        self.sequence_lengths = []

    def encode(self, pairs, instruction):
        import torch
        import torch.nn.functional as F
        from qwen_vl_utils.vision_process import process_vision_info
        if not pairs or any((not text and image is None) or (text is not None and not isinstance(text, str))
                            or (isinstance(text, str) and not text.strip()) for text, image in pairs):
            raise ValueError("invalid or empty embedding input")
        conversations = []
        for text, image in pairs:
            content = []
            if image is not None:
                if not isinstance(image, Image.Image):
                    raise ValueError("image must be PIL Image")
                content.append({"type": "image", "image": image.convert("RGB"),
                                "min_pixels": 4096, "max_pixels": self.max_pixels})
            if text is not None:
                content.append({"type": "text", "text": text})
            conversations.append([{"role": "system", "content": [{"type": "text", "text": instruction}]},
                                  {"role": "user", "content": content}])
        prompts = self.processor.apply_chat_template(conversations, add_generation_prompt=True, tokenize=False)
        images, _, video_kwargs = process_vision_info(conversations, image_patch_size=16,
                                                       return_video_metadata=True, return_video_kwargs=True)
        inputs = self.processor(text=prompts, images=images, videos=None, truncation=False,
                                padding=True, do_resize=False, return_tensors="pt", **video_kwargs)
        lengths = inputs["attention_mask"].sum(dim=1).tolist()
        if max(lengths) > 8192:
            raise ValueError("source evidence exceeds 8192 tokens; refusing truncation")
        self.sequence_lengths.extend(int(x) for x in lengths)
        placement = next(self.model.parameters()).device
        inputs = {key: value.to(placement) if isinstance(value, torch.Tensor) else value
                  for key, value in inputs.items()}
        with torch.inference_mode():
            output = self.model(**inputs)
            mask = inputs["attention_mask"]
            last = mask.shape[1] - 1 - mask.flip(dims=[1]).int().argmax(dim=1)
            pooled = output.last_hidden_state[torch.arange(len(pairs), device=placement), last]
            vectors = F.normalize(pooled.float(), p=2, dim=-1).cpu().numpy()
        if vectors.shape != (len(pairs), 2048):
            raise ValueError("wrong model output shape")
        return [validate_vector(v, self.identity, self.identity) for v in vectors]


def create_run_dir(name):
    target = ROOT / "artifacts/phase4c" / name
    target.mkdir(parents=True, exist_ok=False)
    return target


def gpu_run(name):
    import torch
    corpus, questions, fingerprints = load_frozen()
    target = create_run_dir(name)
    measurements = {"status": "started", "fingerprints": fingerprints,
                    "versions": {p: metadata.version(p) for p in PACKAGES},
                    "python": sys.version, "snapshot": str(SNAPSHOT),
                    "snapshot_weight_sha256": sha(SNAPSHOT / "model.safetensors"),
                    "gpu_free_before_mib": gpu_free(), "gpu_name": torch.cuda.get_device_name(0)}
    (target / "measurements.json").write_text(json.dumps(measurements, indent=2))
    try:
        with Sampler() as sampler:
            started = time.perf_counter()
            embedder = Embedder("cuda", 524288)
            torch.cuda.synchronize()
            measurements["initialization_s"] = time.perf_counter() - started
            measurements.update(identity=embedder.identity, placement=embedder.placement,
                                quantization=embedder.coverage, model_config_type=embedder.config_type,
                                model_hidden_size=embedder.config_hidden,
                                preprocessing=embedder.preprocessing)
            objects = corpus["objects"]
            textual = [o for o in objects if o["kind"] == "text"]
            visual = [o for o in objects if o["kind"] != "text"]
            vectors = {}
            timings = {"text_batches_s": [], "visual_A_s": [], "visual_B_s": [], "visual_C_s": [],
                       "query_s": {}}
            started = time.perf_counter()
            for i in range(0, len(textual), 4):
                batch = textual[i:i + 4]
                mark = time.perf_counter()
                result = embedder.encode([(o["original_text"], None) for o in batch], DOC_INSTRUCTION)
                torch.cuda.synchronize()
                timings["text_batches_s"].append(time.perf_counter() - mark)
                vectors.update({("text", o["id"]): v for o, v in zip(batch, result)})
            measurements["text_embedding_s"] = time.perf_counter() - started
            for o in visual:
                with Image.open(ROOT / o["asset_path"]) as source_image:
                    picture = source_image.convert("RGB")
                for variant, pair in (("A", (None, picture)),
                                      ("B", (o["original_text"] + ("; " + o["associated_caption"] if o.get("associated_caption") else ""), None)),
                                      ("C", (o["original_text"] + ("; " + o["associated_caption"] if o.get("associated_caption") else ""), picture))):
                    mark = time.perf_counter()
                    vectors[(variant, o["id"])] = embedder.encode([pair], DOC_INSTRUCTION)[0]
                    torch.cuda.synchronize()
                    timings[f"visual_{variant}_s"].append(time.perf_counter() - mark)
            measurements["primary_corpus_embedding_s"] = (measurements["text_embedding_s"]
                + sum(timings["visual_C_s"]))
            measurements["all_three_representations_embedding_s"] = (measurements["text_embedding_s"]
                + sum(sum(timings[f"visual_{v}_s"]) for v in "ABC"))
            probe = (textual[0]["original_text"], None)
            first = vectors[("text", textual[0]["id"])]
            repeated = embedder.encode([probe], DOC_INSTRUCTION)[0]
            batch_probe = embedder.encode([probe, (textual[1]["original_text"], None)], DOC_INSTRUCTION)[0]
            measurements["repeat_cosine"] = float(first @ repeated)
            measurements["batch_consistency_cosine"] = float(first @ batch_probe)
            assert measurements["repeat_cosine"] >= .999
            assert measurements["batch_consistency_cosine"] >= .999
            with Image.open(ROOT / visual[0]["asset_path"]) as source_image:
                picture = source_image.convert("RGB")
            image_repeat = embedder.encode([(None, picture)], DOC_INSTRUCTION)[0]
            measurements["image_repeat_cosine"] = float(image_repeat @ vectors[("A", visual[0]["id"])])
            assert measurements["image_repeat_cosine"] >= .999
            query_vectors = {}
            for q in questions["questions"]:
                mark = time.perf_counter()
                query_vectors[q["id"]] = embedder.encode([(q["question"], None)], QUERY_INSTRUCTION)[0]
                torch.cuda.synchronize()
                timings["query_s"][q["id"]] = time.perf_counter() - mark
            rankings = {}
            for variant in "ABC":
                rows = [(o, vectors[("text", o["id"])]) if o["kind"] == "text"
                        else (o, vectors[(variant, o["id"])]) for o in objects]
                rankings[variant] = {}
                for mode in ("raw", "filtered", "balanced"):
                    results = []
                    for q in questions["questions"]:
                        mark = time.perf_counter()
                        hits = rank(query_vectors[q["id"]], rows, embedder.identity,
                                    embedder.identity, mode, q["category"])
                        search_s = time.perf_counter() - mark
                        judgment = judge(q, hits)
                        results.append({"question_id": q["id"], "hits": hits, "judgment": judgment,
                                        "search_s": search_s, "query_encode_s": timings["query_s"][q["id"]]})
                    rankings[variant][mode] = results
            np.savez_compressed(target / "vectors.npz", **{
                f"{variant}__{object_id}": value for (variant, object_id), value in vectors.items()})
            (target / "rankings.json").write_text(json.dumps(rankings, indent=2))
            measurements["timings"] = timings
            measurements["sequence_length_max"] = max(embedder.sequence_lengths)
            measurements["vectors_validated"] = len(vectors) + len(query_vectors)
            measurements["torch_peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
            measurements["torch_peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
            measurements["status"] = "completed"
            del embedder
            gc.collect()
            torch.cuda.empty_cache()
        measurements["peak_tree_rss_bytes"] = sampler.peak_tree_rss
        measurements["peak_process_gpu_mib_sampled"] = sampler.peak_gpu_mib
        measurements["gpu_samples"] = sampler.gpu_samples
    except Exception as exc:
        measurements["status"] = "failed"
        measurements["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        measurements["gpu_free_after_mib"] = gpu_free()
        (target / "measurements.json").write_text(json.dumps(measurements, indent=2))


def cpu_child(name):
    import torch
    corpus, _, fingerprints = load_frozen()
    target = create_run_dir(name)
    result = {"status": "started", "fingerprints": fingerprints,
              "versions": {p: metadata.version(p) for p in PACKAGES}, "cuda_visible_devices": os.getenv("CUDA_VISIBLE_DEVICES"),
              "device": "cpu", "compute_dtype": "float32", "max_pixels": 262144}
    try:
        torch.set_num_threads(4)
        t = time.perf_counter()
        embedder = Embedder("cpu", 262144)
        result.update(initialization_s=time.perf_counter() - t, identity=embedder.identity,
                      placement=embedder.placement, quantization=embedder.coverage)
        text = next(o for o in corpus["objects"] if o["kind"] == "text")
        visual = next(o for o in corpus["objects"] if o["kind"] == "figure")
        t = time.perf_counter()
        a = embedder.encode([(text["original_text"], None)], DOC_INSTRUCTION)[0]
        result["text_s"] = time.perf_counter() - t
        with Image.open(ROOT / visual["asset_path"]) as source_image:
            picture = source_image.convert("RGB")
        t = time.perf_counter()
        b = embedder.encode([(None, picture)], DOC_INSTRUCTION)[0]
        result["image_s"] = time.perf_counter() - t
        result["vector_norms"] = [float(np.linalg.norm(a)), float(np.linalg.norm(b))]
        result["status"] = "completed"
    except Exception as exc:
        result["status"] = "failed"
        result["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        (target / "measurements.json").write_text(json.dumps(result, indent=2))


def cpu_parent(name):
    target = ROOT / "artifacts/phase4c" / name
    assert not target.exists()
    memory = psutil.virtual_memory()
    if memory.available < 12 * 1024**3:
        raise RuntimeError("Less than 12 GiB host RAM available; CPU trial aborted")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="4", MKL_NUM_THREADS="4")
    command = [sys.executable, "-B", str(Path(__file__)), "--cpu-child", name]
    started = time.monotonic()
    process = subprocess.Popen(command, env=env, start_new_session=True)
    peak = 0
    reason = None
    while process.poll() is None:
        tree = psutil.Process(process.pid)
        try:
            rss = sum(p.memory_info().rss for p in [tree, *tree.children(recursive=True)] if p.is_running())
            peak = max(peak, rss)
            if rss > 10 * 1024**3:
                reason = "process-tree RSS exceeded 10 GiB"
            elif time.monotonic() - started > 300:
                reason = "300-second wall time exceeded"
        except psutil.Error:
            pass
        if reason:
            import signal
            os.killpg(process.pid, signal.SIGKILL)
            break
        time.sleep(.2)
    process.wait()
    target.mkdir(parents=True, exist_ok=True)
    summary = {"enforcement": "parent-monitored process tree, 200 ms polling; SIGKILL on limit",
               "wall_s": time.monotonic() - started, "peak_tree_rss_bytes_sampled": peak,
               "exit_code": process.returncode, "termination_reason": reason}
    (target / "supervisor.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", metavar="RUN")
    parser.add_argument("--cpu", metavar="RUN")
    parser.add_argument("--cpu-child", metavar="RUN")
    args = parser.parse_args()
    if sum(bool(x) for x in (args.gpu, args.cpu, args.cpu_child)) != 1:
        parser.error("select exactly one run")
    if args.gpu:
        gpu_run(args.gpu)
    elif args.cpu:
        cpu_parent(args.cpu)
    else:
        cpu_child(args.cpu_child)
