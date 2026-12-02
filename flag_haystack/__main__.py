"""CLI: fetch-prose, verify, generate, materialize and score.

The default split is v4; --split also accepts a generated private split directory.
"""

from __future__ import annotations

import argparse
import json
import secrets
import statistics
import sys
import urllib.request
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from flag_haystack import carriers as C
from flag_haystack import protocol as P

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
PROSE_MANIFEST = DATA / "prose_carrier_manifest.json"
DEFAULT_PROSE_DIR = DATA / "prose"
SPLIT_DIRS = {"v4": DATA / "v4"}
PREDICTION_FIELDS = ("prediction", "raw_output", "generated_text", "pred", "output")
FACTORS = ("encoding", "carrier", "query_id", "depth_percent")


def _json(path: Path) -> dict[str, Any]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{path}: expected a JSON object")
    return payload


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def load_split(split: str) -> tuple[Path, list[dict[str, Any]], P.SplitSpec, str]:
    """Load and validate a split; check its manifest hash. Returns (dir, cases, spec, sha256)."""
    split_dir = SPLIT_DIRS.get(split, Path(split))
    cases_path = split_dir / "cases.jsonl"
    cases = P.load_cases(cases_path)
    spec = P.validate_cases(cases)
    digest = P.sha256_file(cases_path)
    manifest = _json(split_dir / "manifest.json")
    _require(manifest.get("protocol_id") == spec.protocol_id, f"{split_dir}: manifest protocol ID mismatch")
    _require(manifest.get("cases_sha256") == digest, f"{split_dir}: cases.jsonl does not match manifest.json")
    _require(manifest.get("case_count") == spec.case_count, f"{split_dir}: manifest case count mismatch")
    return split_dir, cases, spec, digest


def prose_dir_or_default(prose_dir: Path | None) -> Path | None:
    if prose_dir is not None:
        return prose_dir
    return DEFAULT_PROSE_DIR if DEFAULT_PROSE_DIR.is_dir() else None


# --------------------------------------------------------------------------
# fetch-prose
# --------------------------------------------------------------------------


def cmd_fetch_prose(args: argparse.Namespace) -> dict[str, Any]:
    manifest = _json(PROSE_MANIFEST)
    source = manifest["pinned_source"]
    repository = source["repository"].removeprefix("https://github.com/")
    base = f"https://raw.githubusercontent.com/{repository}/{source['commit']}/{source['path']}"
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    fetched = 0
    for entry in manifest["files"]:
        path = out / entry["name"]
        if path.is_file() and P.sha256_text(path.read_text(encoding="utf-8")) == entry["text_sha256"]:
            continue
        with urllib.request.urlopen(f"{base}/{entry['name']}", timeout=60) as response:
            path.write_bytes(response.read())
        fetched += 1
    P.load_prose_carrier(out, PROSE_MANIFEST)
    return {"status": "PASS", "output_dir": str(out), "files": len(manifest["files"]), "downloaded": fetched}


# --------------------------------------------------------------------------
# verify
# --------------------------------------------------------------------------


def verify_receipts(split_dir: Path, cases: list[dict[str, Any]], digest: str) -> int:
    receipt_dir = split_dir / "receipts"
    if not receipt_dir.is_dir():
        return 0
    expected_ids = [case["case_id"] for case in cases]
    count = 0
    for path in sorted(receipt_dir.glob("*.json")):
        receipt = _json(path)
        if "prompt_records" not in receipt:
            continue
        rows = receipt["prompt_records"]
        _require(receipt.get("cases_sha256") == digest, f"{path.name}: cases hash mismatch")
        _require([row["case_id"] for row in rows] == expected_ids, f"{path.name}: case order mismatch")
        for row in rows:
            span = int(row["target_token_end"]) - int(row["target_token_start"])
            _require(span > 0 and span == int(row["target_tokens"]), f"{path.name}: bad target span")
        lengths = [int(row["prompt_tokens"]) for row in rows]
        _require(receipt.get("prompt_token_range") == [min(lengths), max(lengths)], f"{path.name}: token range")
        count += 1
    return count






def carrier_hashes(prose_dir: Path | None = None) -> dict[str, str]:
    hashes = {name: P.sha256_text(C.synthetic_carrier(name)) for name in C.SYNTHETIC_CARRIERS}
    if prose_dir is not None:
        essays = P.repeat_to_minimum(P.load_prose_carrier(prose_dir, PROSE_MANIFEST))
        hashes["prose"] = P.sha256_text(C.prose_carrier(essays))
    return hashes




# --------------------------------------------------------------------------
# generate
# --------------------------------------------------------------------------




def cmd_verify(args: argparse.Namespace) -> dict[str, Any]:
    split_dir, cases, spec, digest = load_split("v4")
    prose_dir = prose_dir_or_default(args.prose_dir)
    hashes = carrier_hashes(prose_dir)
    manifest = _json(split_dir / "manifest.json")
    for carrier, value in hashes.items():
        _require(value == manifest["carrier_sha256"][carrier], f"{carrier}: carrier hash mismatch")
    return {"status": "PASS", "v4": {"cases": len(cases), "cases_sha256": digest,
            "receipts": verify_receipts(split_dir, cases, digest)},
            "carriers_verified": sorted(hashes), "prose_carrier_verified": prose_dir is not None}


def cmd_generate(args: argparse.Namespace) -> dict[str, Any]:
    out = args.output_dir
    cases_path, manifest_path = out / "cases.jsonl", out / "manifest.json"
    if cases_path.exists() or manifest_path.exists():
        raise ValueError(f"refusing to overwrite an existing split in {out}")
    spec = P.V4
    sources = []
    used = set()
    while len(sources) < spec.case_count:
        source = secrets.token_bytes(P.SOURCE_BYTES)
        if source not in used:
            used.add(source)
            sources.append(source)
    cases = P.build_cases(spec, sources)
    out.mkdir(parents=True, exist_ok=True)
    P.write_cases(cases_path, cases)
    manifest = {"protocol_id": spec.protocol_id, "split": "private",
        "created_utc": datetime.now(timezone.utc).isoformat(), "case_count": len(cases),
        "encodings": list(spec.encodings), "source_bits_per_case": P.SOURCE_BITS,
        "rng": "Python secrets.token_bytes (operating-system CSPRNG)",
        "cases_sha256": P.sha256_file(cases_path),
        "carrier_sha256": carrier_hashes(prose_dir_or_default(None)),
        "replicates": spec.replicates, "depth_offsets": list(spec.depth_offsets),
        "origin_counts": {P.ORIGIN_FRESH: len(cases)},
        "usage_policy": "Evaluation only; do not use for training or tuning."}
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    load_split(str(out))
    return {"status": "PASS", "output_dir": str(out), "cases": len(cases), "cases_sha256": manifest["cases_sha256"]}


# --------------------------------------------------------------------------
# materialize
# --------------------------------------------------------------------------


def cmd_materialize(args: argparse.Namespace) -> dict[str, Any]:
    from flag_haystack import prompts

    if args.output.exists() and not args.overwrite:
        raise ValueError(f"refusing to overwrite {args.output}; pass --overwrite")
    _, cases, spec, digest = load_split(args.split)
    if args.limit is not None:
        cases = cases[: args.limit]
    try:
        from transformers import AutoTokenizer
    except ImportError as error:
        raise ValueError("materialize requires the 'transformers' package") from error
    tokenizer = AutoTokenizer.from_pretrained(str(args.tokenizer), use_fast=True)
    use_chat_template = not args.no_chat_template
    if use_chat_template and not getattr(tokenizer, "chat_template", None):
        raise ValueError("tokenizer has no chat template; pass --no-chat-template to use the plain wrapper")

    expected: dict[str, dict[str, Any]] = {}
    if args.receipt is not None:
        receipt = _json(args.receipt)
        _require(receipt.get("cases_sha256") == digest, "receipt was made for a different cases.jsonl")
        _require(receipt.get("context_length") == args.context_length, "receipt context length differs")
        _require(receipt.get("model_arch") == args.model_arch, "receipt model_arch differs")
        _require(receipt.get("use_chat_template") is use_chat_template, "receipt chat-template setting differs")
        expected = {row["case_id"]: row for row in receipt["prompt_records"]}

    carrier_tokens = prompts.carrier_token_cache(
        tokenizer,
        {case["carrier"] for case in cases},
        args.context_length,
        prose_dir_or_default(args.prose_dir),
        PROSE_MANIFEST,
        spec.protocol_id,
    )
    rows, receipt_rows = [], []
    for case in cases:
        record = prompts.materialize_case(
            tokenizer, case, carrier_tokens[case["carrier"]], args.context_length, use_chat_template, args.model_arch
        )
        pin = expected.get(case["case_id"])
        if pin is not None:
            for field in ("prompt_sha256", "prompt_tokens", "target_token_start", "target_token_end"):
                _require(record[field] == pin[field], f"{case['case_id']}: {field} drifted from the receipt")
        receipt_rows.append({k: record[k] for k in ("prompt_sha256", "prompt_tokens", "target_token_start", "target_token_end", "target_tokens")} | {"case_id": case["case_id"]})
        meta = {k: case[k] for k in FACTORS + ("replicate", "pair_index") if k in case}
        rows.append({**record, "protocol_id": spec.protocol_id, **meta})

    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output.with_name(f".{args.output.name}.tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    tmp.replace(args.output)

    if args.write_receipt is not None:
        _require(args.limit is None, "--write-receipt needs the complete split (no --limit)")
        lengths = [row["prompt_tokens"] for row in receipt_rows]
        tokenizer_dir = Path(args.tokenizer) if Path(args.tokenizer).is_dir() else None
        receipt = {
            "schema": "flag_in_haystack_receipt_v1",
            "protocol_id": spec.protocol_id,
            "cases_sha256": digest,
            "case_count": len(receipt_rows),
            "context_length": args.context_length,
            "model_arch": args.model_arch,
            "use_chat_template": use_chat_template,
            "tokenizer_id": args.tokenizer_id or str(args.tokenizer),
            **prompts.tokenizer_fingerprint(tokenizer, tokenizer_dir),
            "prompt_token_range": [min(lengths), max(lengths)],
            "prompt_records": receipt_rows,
        }
        args.write_receipt.parent.mkdir(parents=True, exist_ok=True)
        args.write_receipt.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    return {
        "status": "PASS",
        "rows": len(rows),
        "output": str(args.output),
        "output_sha256": P.sha256_file(args.output),
        "receipt_checked": len(expected) > 0,
    }


# --------------------------------------------------------------------------
# score
# --------------------------------------------------------------------------


def _summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    exact = sum(row["score"]["exact_span_recovery"] for row in rows)
    strict = sum(row["score"]["strict_output_exact"] for row in rows)
    return {
        "cases": n,
        "exact_span_recovery_count": exact,
        "exact_span_recovery_rate": exact / n,
        "strict_output_exact_count": strict,
        "strict_output_exact_rate": strict / n,
        "mean_char_accuracy": statistics.fmean(row["score"]["char_accuracy"] for row in rows),
    }


def _read_predictions(path: Path) -> list[dict[str, Any]]:
    text = path.read_text(encoding="utf-8")
    rows = json.loads(text) if path.suffix.lower() == ".json" else [json.loads(l) for l in text.split("\n") if l.strip()]
    _require(isinstance(rows, list) and rows and all(isinstance(r, dict) for r in rows), "predictions must be JSON objects")
    return rows


def cmd_score(args: argparse.Namespace) -> dict[str, Any]:
    _, cases, spec, digest = load_split(args.split)
    by_id = {case["case_id"]: case for case in cases}
    scored, seen = [], set()
    for row in _read_predictions(args.predictions):
        case_id = row.get("case_id", row.get("id", row.get("_id")))
        _require(case_id in by_id, f"unknown case ID: {case_id!r}")
        _require(case_id not in seen, f"duplicate case ID: {case_id}")
        seen.add(case_id)
        output = next((row[f] for f in PREDICTION_FIELDS if isinstance(row.get(f), str)), None)
        _require(output is not None, f"{case_id}: needs one of {', '.join(PREDICTION_FIELDS)}")
        case = by_id[case_id]
        scored.append({"case": case, "score": P.score_output(output, case["target"])})
    if not args.allow_subset:
        missing = sorted(set(by_id) - seen)
        _require(not missing, f"{len(missing)} cases missing (first: {missing[:3]}); pass --allow-subset")
    factors = FACTORS + ("replicate", "origin")
    marginals = {}
    for factor in factors:
        groups: dict[Any, list] = defaultdict(list)
        for row in scored:
            groups[row["case"][factor]].append(row)
        marginals[factor] = [{factor: key, **_summarize(groups[key])} for key in sorted(groups, key=str)]
    report = {
        "schema": "flag_in_haystack_score_v1",
        "protocol_id": spec.protocol_id,
        "cases_sha256": digest,
        "predictions_sha256": P.sha256_file(args.predictions),
        "complete_split": len(scored) == spec.case_count,
        "overall": _summarize(scored),
        "marginals": marginals,
    }
    return report




# --------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m flag_haystack", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("fetch-prose", help="download the prose essays from the pinned source and verify them")
    p.add_argument("--output-dir", type=Path, default=DEFAULT_PROSE_DIR)

    p = sub.add_parser("verify", help="check the dataset and carriers")
    p.add_argument("--prose-dir", type=Path, help="prose essays to verify (default: data/prose if present)")

    p = sub.add_parser("generate", help="write a fresh private split with the benchmark design")
    p.add_argument("--output-dir", type=Path, required=True)

    p = sub.add_parser("materialize", help="render tokenizer-specific prompts")
    p.add_argument("--split", default="v4")
    p.add_argument("--tokenizer", required=True, help="tokenizer directory or Hugging Face model ID")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--prose-dir", type=Path, help="prose essays (default: data/prose)")
    p.add_argument("--context-length", type=int, default=32000)
    p.add_argument("--model-arch", choices=("llama", "mistral", "qwen2", "qwen3"), default="llama")
    p.add_argument("--no-chat-template", action="store_true")
    p.add_argument("--receipt", type=Path, help="fail if any prompt differs from this receipt")
    p.add_argument("--write-receipt", type=Path, help="write a receipt pinning the rendered prompts")
    p.add_argument("--tokenizer-id", help="public model ID to record in a written receipt")
    p.add_argument("--limit", type=int, help="render only the first N cases (smoke tests)")
    p.add_argument("--overwrite", action="store_true")

    p = sub.add_parser("score", help="score model outputs")
    p.add_argument("predictions", type=Path)
    p.add_argument("--split", default="v4")
    p.add_argument("--output", type=Path)
    p.add_argument("--allow-subset", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    handlers = {"fetch-prose": cmd_fetch_prose, "verify": cmd_verify, "generate": cmd_generate, "materialize": cmd_materialize, "score": cmd_score}
    try:
        result = handlers[args.command](args)
    except (KeyError, OSError, TypeError, ValueError, json.JSONDecodeError) as error:  # URLError is an OSError
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    text = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if getattr(args, "output", None) is not None and args.command == "score":
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
        print(args.output)
    else:
        print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
