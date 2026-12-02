"""Evaluate exact, already templated Flag-in-Haystack prompts with NVIDIA kvpress.

Run from flag-in-haystack: python -m flag_haystack.kvpress_eval --help.
Only prefill presses are supported. The query is visible during compression.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib.metadata
import json
import random
import subprocess
import time
from collections import defaultdict
from pathlib import Path

from flag_haystack import prompts
from flag_haystack.__main__ import PROSE_MANIFEST, cmd_score, load_split, prose_dir_or_default
from flag_haystack.protocol import score_output, sha256_file

ALIASES = {
    "snapkv": "SnapKVPress", "expected_attention": "ExpectedAttentionPress",
    "streaming_llm": "StreamingLLMPress", "knorm": "KnormPress", "random": "RandomPress",
    "tova": "TOVAPress", "pyramidkv": "PyramidKVPress", "lagkv": "LagKVPress",
    "keydiff": "KeyDiffPress", "compactor": "CompactorPress", "leverage": "LeverageScorePress",
}


def build_press(name, ratio):
    import kvpress
    if name in ("adakv", "adakv_snapkv"):
        return kvpress.AdaKVPress(kvpress.SnapKVPress(compression_ratio=ratio))
    if name == "adakv_expected_attention":
        return kvpress.AdaKVPress(kvpress.ExpectedAttentionPress(compression_ratio=ratio, epsilon=1e-2))
    if name in ("chunkkv", "chunkkv_snapkv"):
        return kvpress.ChunkKVPress(kvpress.SnapKVPress(compression_ratio=ratio), chunk_length=20)
    cls = getattr(kvpress, ALIASES.get(name, name))
    if not issubclass(cls, kvpress.ScorerPress):
        raise ValueError("unsupported prefill press; use an explicit wrapper alias")
    return cls(compression_ratio=ratio)


def read_completed(path, case_ids):
    """Validate a resumable JSONL; discard only a torn final write."""
    if not path.exists():
        return {}
    rows = {}
    data = path.read_bytes()
    lines = data.splitlines(keepends=True)
    offset = 0
    for index, line in enumerate(lines):
        try:
            row = json.loads(line)
        except (ValueError, UnicodeDecodeError):
            if index != len(lines) - 1 or line.endswith(b"\n"):
                raise ValueError(f"corrupt predictions: {path}:{index + 1}")
            with path.open("r+b") as handle:
                handle.truncate(offset)
            break
        if row.get("id") not in case_ids or row["id"] in rows:
            raise ValueError(f"unknown or duplicate prediction ID in {path}")
        if not isinstance(row.get("prediction"), str) or "score" not in row:
            raise ValueError(f"invalid prediction in {path}")
        rows[row["id"]] = row
        offset += len(line)
    # A valid final JSON object may have been flushed without its newline.
    if rows and offset == len(data) and not data.endswith(b"\n"):
        with path.open("ab") as handle:
            handle.write(b"\n")
    return rows


def select_cases(cases, limit, seed):
    """Round robin over encoding/carrier strata; selection never uses outcomes."""
    if limit is None:
        return cases
    if limit < 1 or limit > len(cases):
        raise ValueError(f"limit must be between 1 and {len(cases)}")
    rng = random.Random(seed)
    groups = defaultdict(list)
    for case in cases:
        groups[(case["encoding"], case["carrier"])].append(case)
    keys = sorted(groups)
    rng.shuffle(keys)
    for group in groups.values():
        rng.shuffle(group)
    selected = []
    while len(selected) < limit:
        for key in keys:
            if groups[key]:
                selected.append(groups[key].pop())
                if len(selected) == limit:
                    break
    return sorted(selected, key=lambda c: c["case_index"])


def decode(model, tokenizer, ids, press, max_new_tokens):
    """Use upstream press hooks, preserving the exact receipt token sequence.

    Hold out the final prompt token to obtain logits *after* compression.
    RoPE positions continue from the original length, never compressed length.
    """
    import torch
    from transformers import DynamicCache

    cache = DynamicCache()
    prefix = ids[:, :-1]
    torch.cuda.synchronize(model.device)
    start = time.perf_counter()
    with press(model) if press is not None else contextlib.nullcontext():
        model.model(input_ids=prefix, past_key_values=cache, use_cache=True)
    torch.cuda.synchronize(model.device)
    prefill_seconds = time.perf_counter() - start
    lengths = [cache.get_seq_length(i) for i in range(len(cache))]
    # AdaKV uses upstream's masked-head implementation: physical storage stays
    # full while masked entries no longer participate in attention.
    effective_lengths = []
    for i, layer in enumerate(model.model.layers):
        masked = getattr(layer.self_attn, "masked_key_indices", None)
        pruned = len(masked[0]) if masked is not None else 0
        effective_lengths.append(lengths[i] - pruned / model.config.num_key_value_heads)
    generated = []
    eos = model.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, list) else [eos])
    current = ids[:, -1:]
    for position in range(ids.shape[1] - 1, ids.shape[1] - 1 + max_new_tokens):
        positions = torch.tensor([[position]], device=model.device)
        out = model(input_ids=current, past_key_values=cache, position_ids=positions,
                    cache_position=positions[0], use_cache=True, logits_to_keep=1)
        current = out.logits[:, -1].argmax(-1, keepdim=True)
        token = current.item()
        generated.append(token)
        if token in eos:
            break
    torch.cuda.synchronize(model.device)
    return tokenizer.decode(generated, skip_special_tokens=True), {
        "prefill_seconds": prefill_seconds, "total_seconds": time.perf_counter() - start,
        "generated_tokens": len(generated), "prefill_tokens": prefix.shape[1],
        "cache_tokens_per_layer": lengths,
        "effective_cache_tokens_per_layer": effective_lengths,
        "physical_retained_fraction": sum(lengths) / (len(lengths) * prefix.shape[1]),
        "actual_retained_fraction": sum(effective_lengths) / (len(lengths) * prefix.shape[1]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--model-arch", choices=prompts.MODEL_ARCHS, default="qwen3")
    parser.add_argument("--split", default="v4")
    parser.add_argument("--context-length", type=int, default=32000)
    parser.add_argument("--presses", nargs="+", default=["full", "snapkv", "expected_attention"])
    parser.add_argument("--compression-ratios", nargs="+", type=float, default=[0.9],
                        help="Fraction REMOVED, so 0.9 retains 10%%")
    parser.add_argument("--limit", type=int, help="Stratified subset; omit for complete split")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--attn-implementation", default="sdpa")
    parser.add_argument("--prose-dir", type=Path)
    parser.add_argument("--receipt", type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--resume", action="store_true", help="Resume only an identical recorded configuration")
    args = parser.parse_args()
    if args.context_length < 256 or args.max_new_tokens < 1:
        parser.error("context length must be >=256 and max-new-tokens >=1")
    if any(not 0 <= ratio < 1 for ratio in args.compression_ratios):
        parser.error("compression ratios must be in [0, 1)")
    if args.resume:
        if not (args.output_dir / "run.json").is_file():
            parser.error("--resume requires an existing run.json")
    else:
        args.output_dir.mkdir(parents=True, exist_ok=False)
    import torch
    import kvpress
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(args.seed)
    _, cases, spec, digest = load_split(args.split)
    cases = select_cases(cases, args.limit, args.seed)
    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    expected = {}
    if args.receipt:
        receipt = json.loads(args.receipt.read_text())
        for key, value in {"cases_sha256": digest, "context_length": args.context_length,
                           "model_arch": args.model_arch, "use_chat_template": True}.items():
            if receipt[key] != value:
                raise ValueError(f"receipt {key} differs")
        expected = {r["case_id"]: r for r in receipt["prompt_records"]}
    carrier_cache = prompts.carrier_token_cache(tokenizer, {c["carrier"] for c in cases},
        args.context_length, prose_dir_or_default(args.prose_dir), PROSE_MANIFEST, spec.protocol_id)
    rows = []
    for case in cases:
        row = prompts.materialize_case(tokenizer, case, carrier_cache[case["carrier"]],
                                      args.context_length, True, args.model_arch)
        if args.receipt:
            for key in ("prompt_sha256", "prompt_tokens", "target_token_start", "target_token_end"):
                if row[key] != expected[case["case_id"]][key]:
                    raise ValueError(f"{case['case_id']}: receipt {key} drift")
        rows.append(row)
    schedule = []
    for name in args.presses:
        if name == "full":
            schedule.append((name, 0.0, None))
        else:
            for ratio in args.compression_ratios:
                schedule.append((name, ratio, build_press(name, ratio)))
    names = [f"{name}_remove_{ratio:g}" for name, ratio, _ in schedule]
    if len(set(names)) != len(names):
        raise ValueError("duplicate evaluation configurations")
    metadata = {**vars(args), "cases_sha256": digest, "case_ids": [c["case_id"] for c in cases],
                "query_aware": True, "final_prompt_tokens_held_out": 1,
                "protocol_id": spec.protocol_id,
                "versions": {p: importlib.metadata.version(p) for p in ("torch", "transformers", "tokenizers")},
                "kvpress_source": str(Path(kvpress.__file__).resolve()),
                "gpu": torch.cuda.get_device_name(args.device)}
    metadata.pop("resume")
    metadata["per_case_seed"] = "sha256(seed:method:ratio:case_id), first 8 hex digits"
    metadata["adapter_sha256"] = sha256_file(Path(__file__))
    metadata["batch_decoder_sha256"] = sha256_file(Path(__file__).with_name("kvpress_batch.py"))
    metadata["batching"] = "equal-length buckets; adaptive OOM splitting; no padding"
    metadata["press_configs"] = {label: repr(press) for label, (_, _, press) in zip(names, schedule)}
    repo = Path(kvpress.__file__).resolve().parents[1]
    rev = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True)
    metadata["kvpress_git_commit"] = rev.stdout.strip() if rev.returncode == 0 else None
    if args.resume:
        previous = json.loads((args.output_dir / "run.json").read_text())
        normalized = json.loads(json.dumps(metadata, default=str))
        for key, value in normalized.items():
            if previous.get(key) != value:
                raise ValueError(f"resume configuration drift: {key}")
    (args.output_dir / "run.json").write_text(json.dumps(metadata, indent=2, default=str) + "\n")
    # Keep receipt information, without duplicating large prompts.
    (args.output_dir / "prompts.jsonl").write_text("".join(json.dumps({k:v for k,v in row.items() if k not in ("input", "answers")}) + "\n" for row in rows))
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16,
        attn_implementation=args.attn_implementation).to(args.device).eval()
    summary = []
    with torch.inference_mode():
        for name, ratio, press in schedule:
            label = f"{name}_remove_{ratio:g}"
            path = args.output_dir / f"{label}.jsonl"
            completed = read_completed(path, set(metadata["case_ids"])) if args.resume else {}
            with path.open("a" if args.resume else "w") as handle:
                from flag_haystack.kvpress_batch import decode_batch
                # Bucket by exact prompt length: no padding or prompt changes.
                buckets = defaultdict(list)
                for case, row in zip(cases, rows):
                    buckets[row["prompt_tokens"]].append((case, row))
                batch_limit = args.batch_size if name not in ("chunkkv", "random", "leverage", "compactor") else 1
                if batch_limit < 1:
                    raise ValueError("batch-size must be positive")
                pending = [group[i:i+batch_limit] for group in buckets.values() for i in range(0,len(group),batch_limit)]
                while pending:
                    group = pending.pop(0)
                    if all(c["case_id"] in completed for c,r in group):
                        continue
                    case_seed = int(hashlib.sha256(f"{args.seed}:{name}:{ratio}:{','.join(c['case_id'] for c,r in group)}".encode()).hexdigest()[:8],16)
                    torch.manual_seed(case_seed)
                    ids = torch.cat([tokenizer(row["input"], add_special_tokens=True, return_tensors="pt")["input_ids"] for case,row in group]).to(args.device)
                    try:
                        values = decode_batch(model, tokenizer, ids, press, args.max_new_tokens)
                    except torch.OutOfMemoryError:
                        import gc
                        del ids
                        gc.collect()
                        torch.cuda.empty_cache()
                        if len(group) == 1:
                            raise
                        middle = len(group)//2
                        pending[:0] = [group[:middle], group[middle:]]
                        print(f"{label}: batch {len(group)} OOM; splitting", flush=True)
                        continue
                    for (case,row),(prediction,stats) in zip(group,values):
                        if case["case_id"] in completed:
                            continue
                        record = {"id":case["case_id"],"prediction":prediction,**stats,
                                  "score":score_output(prediction,case["target"])}
                        handle.write(json.dumps(record)+"\n")
                        handle.flush()
                        completed[case["case_id"]] = record
                    progress = {"method":label,"completed":len(completed),"total":len(rows),
                                "actual_batch_size":len(group),"status":"running"}
                    (args.output_dir/"progress.json").write_text(json.dumps(progress)+"\n")
                    print(f"{label} {len(completed)}/{len(rows)} batch={len(group)} time={stats['batch_wall_seconds']:.2f}s",flush=True)
            report = cmd_score(argparse.Namespace(split=args.split, predictions=path, allow_subset=args.limit is not None))
            report["evaluation"] = {"press": name, "compression_ratio": ratio, "query_aware": True}
            (args.output_dir / f"{label}.scores.json").write_text(json.dumps(report, indent=2) + "\n")
            summary.append({"press": name, "compression_ratio": ratio, **report["overall"]})
            (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
            print(json.dumps(summary[-1]), flush=True)
    metadata["prediction_files_sha256"] = {p.name: sha256_file(p) for p in args.output_dir.glob("*.jsonl")}
    (args.output_dir / "run.json").write_text(json.dumps(metadata, indent=2, default=str) + "\n")
    (args.output_dir / "progress.json").write_text(json.dumps({"status": "complete", "methods": len(schedule), "cases_per_method": len(rows)}) + "\n")


if __name__ == "__main__":
    main()
