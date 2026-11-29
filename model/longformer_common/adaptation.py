"""Reusable teacher-guided recovery checkpoints for Longformer evaluation."""
from contextlib import contextmanager
from copy import copy
import fcntl
import gc
import hashlib
import json
from pathlib import Path
import random

import torch
import torch.nn.functional as F
from transformers import AutoConfig, AutoModelForMaskedLM, AutoModelForSequenceClassification

from .hardware_softmax import HardwareSoftmaxRuntime
from . import MODEL_REVISIONS

CACHE_ROOT = Path(__file__).resolve().parents[1] / ".cache" / "sft"


class ApproximateForward(torch.autograd.Function):
    @staticmethod
    def forward(ctx, scores, approximate, exact):
        ctx.save_for_backward(exact)
        ctx.input_dtype = scores.dtype
        return approximate

    @staticmethod
    def backward(ctx, grad_output):
        probabilities, = ctx.saved_tensors
        grad = grad_output.float()
        grad = probabilities * (grad - (grad * probabilities).sum(-1, keepdim=True))
        return grad.to(ctx.input_dtype), None, None


@contextmanager
def training_softmax(profile, input_format="fp16"):
    original_function, original_torch = F.softmax, torch.softmax
    runtime = HardwareSoftmaxRuntime(profile, input_format, original_function)

    def replacement(scores, dim=-1, _stacklevel=3, dtype=None):
        if scores.ndim == 0 or dim not in (-1, scores.ndim - 1) or not scores.shape[-1]:
            return original_function(scores, dim=dim, dtype=dtype)
        with torch.no_grad():
            approximate = runtime(scores, dim=dim, dtype=dtype)
            exact = original_function(scores, dim=-1, dtype=torch.float32)
        return ApproximateForward.apply(scores, approximate, exact)

    def torch_replacement(input, dim, dtype=None):
        return replacement(input, dim=dim, dtype=dtype)

    F.softmax, torch.softmax = replacement, torch_replacement
    try:
        yield runtime
    finally:
        F.softmax, torch.softmax = original_function, original_torch


def _digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def _write(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def _source_signature(source):
    path = Path(source)
    if not path.is_dir():
        return source
    digest = hashlib.sha256()
    weights = sorted(set(path.glob("*.safetensors")) | set(path.glob("pytorch_model*.bin")))
    if not weights:
        raise FileNotFoundError(f"No model weights found in {source}")
    for file in [path / "config.json", *weights]:
        digest.update(file.name.encode())
        with file.open("rb") as stream:
            for block in iter(lambda: stream.read(4 << 20), b""):
                digest.update(block)
    return digest.hexdigest()


def _prepare(task, tokenizer, model, args):
    if task == "imdb":
        from longformer_imdb import imdb_eval as imdb
        train = imdb.load_imdb_split(args.dataset, args.dataset_config, "train", 0,
                                     args.local_files_only, "balanced", 2027)
        test = imdb.load_imdb_split(args.dataset, args.dataset_config, "test", 0,
                                    args.local_files_only, "balanced", 2026)
        excluded = {row["text"] for row in test}
        train = [row for row in train if row["text"] not in excluded]
        dev = imdb.select_samples(train, 512, "balanced", 2029)
        excluded.update(row["text"] for row in dev)
        pool = [row for row in train if row["text"] not in excluded]
        return pool, {cap: dev for cap in (1024, 2048)}, {
            "train": _digest(pool), "validation": _digest(dev), "test": _digest(test),
        }
    from longformer_wiki import mlm_eval as wiki
    train_args, test_args = copy(args), copy(args)
    train_args.dataset_split, test_args.dataset_split = "train", "test"
    train_text, test_text = wiki.load_text_corpus(train_args), wiki.load_text_corpus(test_args)
    excluded = set(test_text.split("\n\n"))
    records = [row for row in train_text.split("\n\n") if row not in excluded]
    order = list(range(len(records)))
    random.Random(2029).shuffle(order)
    dev_indices = set(order[:max(1, len(records) // 20)])
    dev_records = {records[i] for i in dev_indices}
    dev_text = "\n\n".join(records[i] for i in sorted(dev_indices))
    pool_text = "\n\n".join(row for row in records if row not in dev_records)
    windows = lambda text, cap, limit: wiki.build_mlm_windows(
        model, tokenizer, text, cap, 0, limit, .15, 2029, "none")
    return windows(pool_text, 1024, 0), {
        cap: windows(dev_text, cap, 16384) for cap in (1024, 2048, 4096)
    }, {"train": _digest(pool_text), "validation": _digest(dev_text), "test": _digest(test_text)}


def _validate(task, model, tokenizer, dev, args, profile, device):
    if task == "imdb":
        from longformer_imdb import imdb_eval as imdb
        return {cap: imdb.evaluate_profile(model, tokenizer, rows, profile, device, 1, cap,
                                           "cls", args.input_format).macro_f1
                for cap, rows in dev.items()}
    from longformer_wiki.mlm_runner import run_profile
    return {cap: run_profile(args, model, windows, device, profile).top1_accuracy
            for cap, windows in dev.items()}


def ensure_checkpoint(task, source, tokenizer, args, device, profile):
    supplied = getattr(args, "sft_model", "")
    if supplied:
        path = Path(supplied).expanduser().resolve()
        if not (path / "config.json").is_file():
            raise FileNotFoundError(f"SFT_MODEL must contain config.json: {path}")
        config = AutoConfig.from_pretrained(path, local_files_only=True)
        expected_architecture = "LongformerForSequenceClassification" if task == "imdb" else "LongformerForMaskedLM"
        if config.architectures and expected_architecture not in config.architectures:
            raise ValueError("SFT checkpoint has the wrong task architecture")
        if config.model_type != "longformer" or config.vocab_size != len(tokenizer):
            raise ValueError("SFT checkpoint is incompatible with the base tokenizer")
        if task == "imdb" and config.num_labels != 2:
            raise ValueError("IMDb requires a two-label SFT checkpoint")
        return path
    if task == "wiki" and (args.text_file or args.dataset != "Salesforce/wikitext"):
        raise ValueError("Custom MLM evaluation data requires an explicit SFT_MODEL checkpoint")
    factory = AutoModelForSequenceClassification if task == "imdb" else AutoModelForMaskedLM
    steps = getattr(args, "adaptation_steps", None) or (256 if task == "imdb" else 64)
    if steps < 1:
        raise ValueError("Adaptation steps must be positive")
    settings = {"task": task, "source": _source_signature(source), "profile": profile,
                "steps": steps, "seed": 2029, "learning_rate": 3e-6, "accumulate": 4,
                "temperature": 2, "teacher_weight": .9,
                "input_format": getattr(args, "input_format", "fp16"),
                "implementation": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    torch.manual_seed(2029)
    student = factory.from_pretrained(source, local_files_only=args.local_files_only, revision=MODEL_REVISIONS.get(str(source)),
                                     torch_dtype=torch.float32).eval()
    train, dev, data = _prepare(task, tokenizer, student, args)
    settings["data"] = data
    settings["resolved_model_commit"] = getattr(student.config, "_commit_hash", None)
    if hasattr(tokenizer, "backend_tokenizer"):
        tokenizer_state = json.loads(tokenizer.backend_tokenizer.to_str())
        tokenizer_state.pop("truncation", None)
        tokenizer_state.pop("padding", None)
    else:
        tokenizer_state = tokenizer.get_vocab()
    settings["tokenizer"] = _digest(tokenizer_state)
    import transformers
    settings["software"] = {"torch": torch.__version__, "transformers": transformers.__version__}
    source_root = Path(__file__).resolve().parents[1]
    settings["runtime_sources"] = {name: hashlib.sha256((source_root / name).read_bytes()).hexdigest() for name in (
        "softmax_edge_model.py", "longformer_common/hardware_softmax.py",
        "longformer_common/cuda_softmax.py", "longformer_common/cuda_online.py")}
    key = _digest(settings)[:20]
    cache = CACHE_ROOT / task / key
    cache.mkdir(parents=True, exist_ok=True)
    checkpoint = cache / "checkpoint"
    with (cache / "checkpoint.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if ((cache / "complete.json").exists() and (checkpoint / "config.json").exists()
                and (list(checkpoint.glob("*.safetensors")) or list(checkpoint.glob("pytorch_model*.bin")))):
            del student
            return checkpoint
        _write(cache / "settings.json", settings)
        student.to(device)
        teacher = factory.from_pretrained(source, local_files_only=args.local_files_only, revision=MODEL_REVISIONS.get(str(source)),
                                         torch_dtype=torch.float32).to(device).eval().requires_grad_(False)
        before = _validate(task, student, tokenizer, dev, args, profile, device)
        optimizer = torch.optim.AdamW(student.parameters(), lr=3e-6)
        order = list(range(len(train)))
        random.Random(2029).shuffle(order)
        best, selected, history = None, None, []
        position = 0
        candidates = {n for n in (8, 16, 32, 64, 128, 256) if n <= steps} | {steps}
        for step in range(1, steps + 1):
            student.eval()
            optimizer.zero_grad(set_to_none=True)
            for _ in range(4):
                row = train[order[position % len(order)]]
                position += 1
                if task == "imdb":
                    from longformer_imdb.imdb_eval import build_global_attention_mask
                    inputs = dict(tokenizer(row["text"], truncation=True, max_length=1024,
                                            return_tensors="pt"))
                    inputs["global_attention_mask"] = build_global_attention_mask("cls", inputs["input_ids"])
                    inputs["labels"] = torch.tensor([row["label"]])
                else:
                    inputs = {"input_ids": row.input_ids, "attention_mask": row.attention_mask,
                              "labels": row.labels}
                inputs = {k: v.to(device) for k, v in inputs.items()}
                with torch.no_grad():
                    target = teacher(**{k: v for k, v in inputs.items() if k != "labels"}).logits.float()
                    if task == "wiki":
                        target = target[inputs["labels"] != -100]
                    probabilities = (target / 2).softmax(-1)
                with training_softmax(profile, settings["input_format"]):
                    output = student(**inputs)
                    logits = output.logits.float()
                    if task == "wiki":
                        logits = logits[inputs["labels"] != -100]
                    kd = F.kl_div((logits / 2).log_softmax(-1), probabilities, reduction="batchmean") * 4
                    loss = .9 * kd + .1 * output.loss
                    if not torch.isfinite(loss):
                        raise RuntimeError(f"Nonfinite adaptation loss at step {step}")
                    (loss / 4).backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1, error_if_nonfinite=True)
            optimizer.step()
            if step in candidates:
                scores = _validate(task, student, tokenizer, dev, args, profile, device)
                gains = [scores[cap] - before[cap] for cap in dev]
                rank = (min(gains), sum(gains), -step)
                if best is None or rank > best:
                    best, selected = rank, step
                    student.save_pretrained(checkpoint)
                    tokenizer.save_pretrained(checkpoint)
                history.append({"step": step, "validation": scores})
                _write(cache / "validation.json", {"before": before, "history": history,
                                                    "selected_step": selected})
        _write(cache / "complete.json", {"settings": settings, "selected_step": selected})
        del student, teacher, optimizer
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return checkpoint
