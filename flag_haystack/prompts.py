"""Tokenizer-specific prompts with syntax-aware record insertion and pinned receipts."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any

from flag_haystack import carriers as v4
from flag_haystack.protocol import (
    CARRIERS,
    load_prose_carrier,
    repeat_to_minimum,
    sha256_file,
    sha256_text,
)

MODEL_ARCHS = ("llama", "mistral", "qwen2", "qwen3")
QUERY_RESERVE_TOKENS = 128


def tokenize_text(tokenizer: Any, text: str, max_length: int) -> list[int]:
    try:
        return tokenizer(text, add_special_tokens=False, truncation=True, max_length=max_length)["input_ids"]
    except TypeError:
        return tokenizer.encode(text, add_special_tokens=False)[:max_length]


def carrier_token_cache(
    tokenizer: Any,
    carriers: set[str],
    context_length: int,
    prose_dir: Path | None,
    prose_manifest: Path,
    protocol_id: str,
) -> dict[str, list[int]]:
    cache = {}
    for carrier in sorted(carriers):
        if carrier not in CARRIERS:
            raise ValueError(f"unknown carrier: {carrier}")
        if carrier == "prose":
            if prose_dir is None:
                raise ValueError("prose cases require the externally acquired prose directory")
            text = repeat_to_minimum(load_prose_carrier(prose_dir, prose_manifest))
            text = v4.prose_carrier(text)
        else:
            text = v4.synthetic_carrier(carrier)
        cache[carrier] = tokenize_text(tokenizer, text, context_length)
    return cache


def insert_case_context(
    tokenizer: Any,
    case: dict[str, Any],
    carrier_tokens: list[int],
    context_length: int,
) -> str:
    return insert_record_context(tokenizer, case, carrier_tokens, context_length)


def insert_record_context(
    tokenizer: Any,
    case: dict[str, Any],
    carrier_tokens: list[int],
    context_length: int,
) -> str:
    record_tokens = tokenizer.encode(" " + v4.record_text(case) + "\n", add_special_tokens=False)
    available = int(context_length) - len(record_tokens) - QUERY_RESERVE_TOKENS
    if available <= 0:
        raise ValueError(f"context_length={context_length} leaves no carrier capacity")
    if len(carrier_tokens) < available:
        raise ValueError(f"carrier {case['carrier']} has {len(carrier_tokens)} tokens, need {available}")
    selected = carrier_tokens[:available]
    insertion = int(len(selected) * float(case["depth_percent"]) / 100.0)
    text = tokenizer.decode(selected, skip_special_tokens=True)
    prefix = tokenizer.decode(selected[:insertion], skip_special_tokens=True)
    position = len(prefix) if text.startswith(prefix) else int(len(text) * float(case["depth_percent"]) / 100.0)
    context = v4.insert_record(text, case, position)
    if context.count(str(case["target"])) != 1:
        raise ValueError(f"{case['case_id']}: target did not survive context construction exactly once")
    return context


def build_prompt(context: str, case: dict[str, Any], tokenizer: Any, use_chat_template: bool, model_arch: str) -> str:
    query = v4.query_text(case)
    raw_prompt = f"{context}\n\n{query}"
    if use_chat_template:
        kwargs: dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
        if model_arch == "qwen3":
            kwargs["enable_thinking"] = False
        prompt = tokenizer.apply_chat_template([{"role": "user", "content": raw_prompt}], **kwargs)
    else:
        prompt = f"[INST] {raw_prompt} [/INST]"
    if prompt.count(str(case["target"])) != 1:
        raise ValueError(f"{case['case_id']}: target must occur exactly once in the final prompt")
    return prompt


def target_token_span(prompt: str, target: str, offsets: list[tuple[int, int]]) -> tuple[int, int]:
    matches = list(re.finditer(re.escape(target), prompt))
    if len(matches) != 1:
        raise ValueError(f"expected one exact target occurrence, found {len(matches)}")
    char_start, char_end = matches[0].span()
    start = end = None
    for index, (token_start, token_end) in enumerate(offsets):
        if token_start == token_end or token_end <= char_start:
            continue
        if token_start >= char_end:
            break
        if start is None:
            start = index
        end = index + 1
    if start is None or end is None:
        raise ValueError("target does not map to any prompt token")
    return start, end


def materialize_case(
    tokenizer: Any,
    case: dict[str, Any],
    carrier_tokens: list[int],
    context_length: int,
    use_chat_template: bool,
    model_arch: str,
) -> dict[str, Any]:
    context = insert_case_context(tokenizer, case, carrier_tokens, context_length)
    prompt = build_prompt(context, case, tokenizer, use_chat_template, model_arch)
    encoded = tokenizer(prompt, add_special_tokens=True, return_offsets_mapping=True)
    offsets = [(int(a), int(b)) for a, b in encoded["offset_mapping"]]
    start, end = target_token_span(prompt, str(case["target"]), offsets)
    return {
        "id": case["case_id"],
        "input": prompt,
        "answers": [case["target"]],
        "prompt_tokens": len(encoded["input_ids"]),
        "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
        "target_token_start": start,
        "target_token_end": end,
        "target_tokens": end - start,
    }


def tokenizer_fingerprint(tokenizer: Any, tokenizer_dir: Path | None) -> dict[str, Any]:
    files = {}
    if tokenizer_dir is not None and Path(tokenizer_dir).is_dir():
        for name in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
            path = Path(tokenizer_dir) / name
            if path.is_file():
                files[name] = sha256_file(path)
    return {
        "tokenizer_files_sha256": files,
        "chat_template_sha256": sha256_text(str(getattr(tokenizer, "chat_template", None))),
    }
