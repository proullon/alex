"""Unmodified prompts, one fresh conversation each, upstream strict/loose checks."""
import dataclasses
import hashlib
import importlib
import json
import importlib.metadata
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import urlopen

from . import __version__
from .client import AlexClient

REVISION = "8025cf1351da4d3cb8c289afe2d11247623fbdfb"
FILES = ("evaluation_lib.py", "instructions.py", "instructions_registry.py",
         "instructions_util.py", "data/input_data.jsonl")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prepare(source):
    root = Path(source) / "instruction_following_eval"
    for name in FILES:
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://raw.githubusercontent.com/google-research/google-research/{REVISION}/instruction_following_eval/{name}"
        with urlopen(url, timeout=60) as response:
            path.write_bytes(response.read())
    (root / "__init__.py").touch()
    (root / "SOURCE.json").write_text(json.dumps({
        "revision": REVISION, "sha256": {name: digest(root / name) for name in FILES}
    }, indent=2) + "\n")
    # The official verifier uses NLTK sentence tokenization.
    import nltk
    data_dir = str(Path(source).resolve() / "nltk_data")
    nltk.download("punkt", download_dir=data_dir, raise_on_error=True)
    nltk.download("punkt_tab", download_dir=data_dir, raise_on_error=True)
    print(root)


def load_official(source):
    root = Path(source).resolve() / "instruction_following_eval"
    manifest = json.loads((root / "SOURCE.json").read_text())
    if manifest["revision"] != REVISION:
        raise ValueError("IFEval revision differs from this adapter's pinned revision")
    for name in FILES:
        if digest(root / name) != manifest["sha256"][name]:
            raise ValueError(f"Modified IFEval source/data: {name}")
    sys.path.insert(0, str(root.parent))
    module = importlib.import_module("instruction_following_eval.evaluation_lib")
    if Path(module.__file__).resolve() != root / "evaluation_lib.py":
        raise ValueError("A different IFEval module is already loaded")
    # Langdetect can otherwise vary between identical runs.
    import nltk
    nltk.data.path.insert(0, str(root.parent / "nltk_data"))
    from langdetect import DetectorFactory
    DetectorFactory.seed = 0
    return module, root, manifest


def score(official, example, reply):
    return {mode: dataclasses.asdict(getattr(official, f"test_instruction_following_{mode}")(
                example, {example.prompt: reply})) for mode in ("strict", "loose")}


def summarize(records):
    result = {"samples": len(records), "errors": sum(r["error"] is not None for r in records)}
    for mode in ("strict", "loose"):
        scores = [r["scores"][mode] for r in records]
        flags = [flag for s in scores for flag in s["follow_instruction_list"]]
        result[mode] = {
            "prompt_accuracy": sum(s["follow_all_instructions"] for s in scores) / len(scores),
            "instruction_accuracy": sum(flags) / len(flags),
            "instructions": len(flags),
        }
    return result


async def run(args):
    official, root, source = load_official(args.source_dir)
    examples = official.read_prompt_list(str(root / "data/input_data.jsonl"))
    total = len(examples)
    if args.limit:
        examples = random.Random(args.seed).sample(examples, min(args.limit, total))
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError("Output directory must be empty; existing attempts are never overwritten")
    records = []
    async with AlexClient(args.url) as client:
        snapshot = await client.snapshot()
        metadata = {
            "adapter_version": __version__, "benchmark": "IFEval", "source": source,
            "dependencies": {name: importlib.metadata.version(name) for name in
                             ("httpx", "absl-py", "langdetect", "nltk", "immutabledict")},
            "started_at": datetime.now(timezone.utc).isoformat(), "alex": snapshot,
            "model": args.model, "backend": args.backend, "agent_id": args.agent_id,
            "max_planner_depth": args.max_planner_depth, "timeout_secs": args.timeout,
            "seed": args.seed, "sample_keys": [e.key for e in examples],
            "full_dataset": len(examples) == total, "dataset_size": total,
        }
        (out / "run.json").write_text(json.dumps(metadata, indent=2) + "\n")
        for i, example in enumerate(examples):
            events, reply, error, cleanup_error, cid = [], "", None, None, None
            started = time.monotonic()
            try:
                conv = await client.create(f"IFEval {example.key}", args.backend, args.model,
                                           args.agent_id, args.max_planner_depth)
                cid = conv["id"]
                reply = await client.chat(cid, example.prompt, args.timeout, events)
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
            finally:
                if cid is not None:
                    try:
                        await client.detach(cid)
                    except Exception as exc:
                        cleanup_error = f"{type(exc).__name__}: {exc}"
            # Empty replies score false with the upstream grader: errors stay in
            # both denominators. A grader failure aborts rather than inventing a score.
            record = {"key": example.key, "conversation_id": cid,
                      "prompt": example.prompt, "response": reply, "error": error,
                      "cleanup_error": cleanup_error,
                      "elapsed_secs": time.monotonic() - started, "events": events}
            with (out / "attempts.jsonl").open("a") as stream:
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            record["scores"] = score(official, example, reply)
            records.append(record)
            with (out / "responses.jsonl").open("a") as stream:
                stream.write(json.dumps({"prompt": example.prompt, "response": reply}, ensure_ascii=False) + "\n")
            for mode in ("strict", "loose"):
                with (out / f"eval_results_{mode}.jsonl").open("a") as stream:
                    stream.write(json.dumps(record["scores"][mode], ensure_ascii=False) + "\n")
            print(f"{i+1}/{len(examples)} key={example.key} strict={record['scores']['strict']['follow_all_instructions']} error={error is not None}", flush=True)
        summary = summarize(records)
        summary["full_dataset"] = metadata["full_dataset"]
        (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(json.dumps(summary, indent=2))
