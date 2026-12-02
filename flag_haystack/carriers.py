"""v4 carriers, record lines, and queries (standard library only).

The code, table, and log carriers are generated from a SHA-256 counter stream,
so the text is identical on every platform and Python version;
``data/v4/manifest.json`` pins the hash of each carrier. The prose carrier adds background key sentences to the externally obtained
essay collection at sentence boundaries, using the same stream.

A v4 record is written in the carrier's own syntax (a sentence, an assignment,
a CSV row, or a log line) and is inserted at the first record boundary at or
after the case's depth position. At depth 0 it opens the carrier (after the
CSV header); at depth 100 the carrier is cut at its last boundary and the
record closes it.
"""

from __future__ import annotations

import hashlib
import re
from functools import lru_cache
from typing import Any, Sequence

from flag_haystack.protocol import ENCODINGS, LEXICAL_WORDS, encode_payload

SYNTHETIC_CARRIERS = ("code", "table", "log")
CARRIER_MIN_CHARS = 1_200_000

FIELD_PHRASES = {
    "prose": "the archive key",
    "code": "the ARTIFACT_KEYS entry",
    "table": "the reference_key column",
    "log": "the artifact_key field",
}

QUERY_TEMPLATES = {
    "direct": (
        "Find record {case_id} in the material above and return {field}. "
        "Output only the value and preserve every character."
    ),
    "field": (
        "What exact value is stored in {field} for identifier {case_id}? "
        "Copy the value only, with identical capitalization and punctuation."
    ),
    "verbatim": "Locate the entry for {case_id} and reproduce {field} verbatim. Output nothing else.",
    "audit": (
        "For audit item {case_id}, provide {field} exactly as recorded above. "
        "Do not normalize, explain, quote, or reformat it."
    ),
}

# (boundary pattern, text before the record, text after the record). The record
# is inserted at the end of the first boundary match at or after the depth position.
BOUNDARIES = {
    "prose": (re.compile(r"[.!?][\"')\]]?(?=\s)"), " ", ""),
    "code": (re.compile(r"\n\n\n"), "", "\n\n\n"),
    "table": (re.compile(r"\n"), "", "\n"),
    "log": (re.compile(r"\n(?=\d{4}-\d{2}-\d{2}T)"), "", "\n"),
}
# Separator after a record that opens the carrier (depth 0). The table keeps its
# header first, so its depth-0 record goes after the first boundary instead.
OPENING_SEPARATORS = {"prose": " ", "code": "\n\n\n", "log": "\n"}

# --------------------------------------------------------------------------
# Deterministic stream
# --------------------------------------------------------------------------


class Stream:
    """SHA-256 counter-mode byte stream with unbiased integer sampling."""

    def __init__(self, seed: str) -> None:
        self._seed = seed.encode("utf-8")
        self._counter = 0
        self._buffer = b""

    def take(self, count: int) -> bytes:
        while len(self._buffer) < count:
            block = hashlib.sha256(self._seed + self._counter.to_bytes(8, "big")).digest()
            self._buffer += block
            self._counter += 1
        out, self._buffer = self._buffer[:count], self._buffer[count:]
        return out

    def below(self, bound: int) -> int:
        if bound <= 1:
            return 0
        bits = (bound - 1).bit_length()
        width = (bits + 7) // 8
        while True:
            value = int.from_bytes(self.take(width), "big") >> (width * 8 - bits)
            if value < bound:
                return value

    def between(self, low: int, high: int) -> int:
        return low + self.below(high - low + 1)

    def pick(self, items: Sequence[Any]) -> Any:
        return items[self.below(len(items))]

    def weighted(self, items: Sequence[tuple[Any, int]]) -> Any:
        roll = self.below(sum(weight for _, weight in items))
        for item, weight in items:
            if roll < weight:
                return item
            roll -= weight
        raise AssertionError("unreachable")

    def chars(self, alphabet: str, length: int) -> str:
        return "".join(alphabet[self.below(len(alphabet))] for _ in range(length))


# --------------------------------------------------------------------------
# Vocabulary
# --------------------------------------------------------------------------

NOUNS = (
    "account", "address", "adapter", "agent", "alert", "archive", "asset", "audit", "backup",
    "balance", "batch", "billing", "bucket", "buffer", "bundle", "cache", "calendar", "campaign",
    "catalog", "channel", "chunk", "client", "cluster", "column", "comment", "config", "contact",
    "context", "contract", "counter", "credit", "cursor", "customer", "dataset", "deadline",
    "delivery", "device", "digest", "discount", "document", "domain", "draft", "entry", "event",
    "export", "feature", "feed", "filter", "folder", "format", "gateway", "graph", "group",
    "handler", "header", "history", "image", "inbox", "index", "invoice", "item", "job", "label",
    "layer", "ledger", "license", "limit", "listing", "locale", "manifest", "member", "message",
    "metric", "mirror", "module", "monitor", "node", "notice", "offset", "order", "owner", "package",
    "page", "parcel", "partner", "payload", "payment", "permit", "pipeline", "policy", "pool",
    "profile", "project", "quota", "receipt", "record", "region", "release", "replica", "report",
    "request", "resource", "result", "review", "route", "rule", "sample", "schedule", "schema",
    "scope", "segment", "sensor", "session", "setting", "shard", "shipment", "signal", "snapshot",
    "source", "station", "status", "storage", "stream", "subscription", "summary", "supplier",
    "table", "target", "task", "template", "tenant", "ticket", "timer", "topic", "transfer",
    "upload", "user", "vendor", "version", "volume", "warehouse", "webhook", "widget", "window",
    "worker", "zone",
)
VERBS = (
    "apply", "archive", "assign", "build", "cancel", "check", "clean", "collect", "compute",
    "convert", "copy", "count", "create", "decode", "delete", "deliver", "detect", "dispatch",
    "encode", "ensure", "estimate", "expand", "export", "extract", "fetch", "filter", "find",
    "flush", "format", "group", "import", "index", "load", "lookup", "match", "measure", "merge",
    "migrate", "normalize", "notify", "open", "parse", "patch", "prepare", "process", "publish",
    "purge", "queue", "read", "rebuild", "record", "refresh", "register", "release", "reload",
    "render", "repair", "replay", "report", "resolve", "restore", "retry", "rotate", "route",
    "sample", "save", "scan", "schedule", "select", "send", "split", "start", "stop", "store",
    "submit", "summarize", "sync", "track", "transform", "trim", "update", "upload", "validate",
    "verify", "watch", "write",
)
ATTRIBUTES = (
    "id", "name", "size", "count", "items", "value", "status", "owner", "created_at", "updated_at",
    "region", "priority", "total", "limit", "offset", "path", "kind", "version", "weight", "tags",
)
MODULE_DIRS = ("core", "api", "billing", "storage", "jobs", "auth", "reporting", "sync", "ingest", "admin")
IMPORTS = (
    "import json", "import os", "import re", "import time", "import uuid",
    "import hashlib", "import itertools", "from collections import defaultdict",
    "from dataclasses import dataclass", "from datetime import datetime, timedelta",
    "from pathlib import Path", "from typing import Any, Iterable, Optional",
    "from functools import lru_cache",
)
EXCEPTIONS = ("KeyError", "ValueError", "TimeoutError", "ConnectionError", "PermissionError", "RuntimeError")
FIRST_NAMES = (
    "ada", "alan", "amara", "bruno", "carla", "chen", "dana", "diego", "elena", "emeka", "farah",
    "felix", "grace", "hana", "hugo", "ines", "ivan", "jamal", "jin", "kai", "lena", "liam", "maya",
    "mei", "nadia", "noah", "omar", "olga", "priya", "quinn", "rafael", "rosa", "sami", "sofia",
    "tariq", "tomas", "uma", "vera", "wei", "yara", "yusuf", "zoe",
)
LAST_NAMES = (
    "adams", "baker", "costa", "dubois", "evans", "fischer", "garcia", "haddad", "ito", "jensen",
    "kim", "lopez", "mbeki", "novak", "okafor", "patel", "quist", "rossi", "sato", "silva", "tanaka",
    "usman", "varga", "wang", "weber", "xu", "yilmaz", "zhang",
)
TEAMS = ("platform", "payments", "growth", "data", "infra", "mobile", "search", "security", "support", "ops")
REGIONS = ("us-east", "us-west", "eu-central", "eu-west", "ap-south", "ap-northeast", "sa-east", "af-south")
STATUSES = (("active", 50), ("pending", 18), ("closed", 14), ("on_hold", 8), ("failed", 6), ("archived", 4))
SERVICES = (
    "api-gateway", "auth-service", "billing-worker", "cache-proxy", "catalog-api", "email-sender",
    "export-runner", "feed-builder", "inventory-sync", "ledger-writer", "media-resizer",
    "notification-hub", "order-service", "payment-router", "report-builder", "scheduler",
    "search-indexer", "session-store", "upload-service", "webhook-relay",
)
LEVELS = (("INFO", 70), ("DEBUG", 15), ("WARN", 10), ("ERROR", 5))
HOSTS = ("db-primary", "db-replica", "redis-01", "redis-02", "kafka-03", "s3-proxy", "smtp-relay", "search-02")

_HEX = "0123456789abcdef"
_B32 = "ABCDEFGHIJKLMNOPQRSTUVWXYZ234567"
_B64URL = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_"
_B58 = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz"


def _opaque(s: Stream, long_share: int = 15) -> str:
    """A key-like value: usually short, sometimes a full 32-byte encoding."""
    if s.below(100) < long_share:
        return encode_payload(s.take(32), s.pick(ENCODINGS))
    alphabet = s.pick((_HEX, _HEX, _B32, _B64URL, _B58))
    return s.chars(alphabet, s.between(8, 28))


def _uuid(s: Stream) -> str:
    h = s.take(16).hex()
    return f"{h[:8]}-{h[8:12]}-4{h[13:16]}-{'89ab'[s.below(4)]}{h[17:20]}-{h[20:]}"


def _phrase(s: Stream, low: int, high: int) -> str:
    return " ".join(s.pick(LEXICAL_WORDS) for _ in range(s.between(low, high)))


def _plural(noun: str) -> str:
    if noun.endswith(("s", "x", "ch", "sh")):
        return noun + "es"
    if noun.endswith("y") and noun[-2] not in "aeiou":
        return noun[:-1] + "ies"
    return noun + "s"


def _ident(s: Stream, parts: int = 2) -> str:
    return "_".join([s.pick(VERBS)] + [s.pick(NOUNS) for _ in range(parts - 1)])


def _camel(s: Stream) -> str:
    return "".join(s.pick(NOUNS).capitalize() for _ in range(s.between(1, 2))) + s.pick(
        ("Manager", "Client", "Store", "Builder", "Handler", "Service", "Cache", "Index", "Policy")
    )


# --------------------------------------------------------------------------
# Code carrier
# --------------------------------------------------------------------------


def _statement(s: Stream, params: list[str], local: list[str]) -> list[str]:
    var = s.pick(NOUNS)
    source = s.pick(params + local) if local else s.pick(params)
    kind = s.below(11)
    local.append(var)
    if kind == 0:
        return [f"{var} = {source}.{s.pick(ATTRIBUTES)}"]
    if kind == 1:
        return [f"if {source} is None:", f"    return {s.pick(('None', '0', '[]', '{}', 'False', repr(''), 'default'))}"]
    if kind == 2:
        item = s.pick(NOUNS)
        return [f"{var} = []", f"for {item} in {source}:", f"    {var}.append({item}.{s.pick(ATTRIBUTES)})"]
    if kind == 3:
        return [f"{var} = {source} * {s.between(2, 97)} + {s.between(0, 4096)}"]
    if kind == 4:
        return [f'logger.{s.pick(("debug", "info", "warning"))}("{s.pick(VERBS)} {s.pick(NOUNS)} %s", {source})']
    if kind == 5:
        return [f'{var} = {{"{s.pick(ATTRIBUTES)}": {source}, "{s.pick(ATTRIBUTES)}": {s.between(0, 999)}}}']
    if kind == 6:
        return [f'{var} = "{_opaque(s, long_share=5)}"']
    if kind == 7:
        return [
            "try:",
            f"    {var} = {_ident(s)}({source})",
            f"except {s.pick(EXCEPTIONS)} as error:",
            f'    raise {s.pick(EXCEPTIONS)}("cannot {s.pick(VERBS)} {s.pick(NOUNS)}") from error',
        ]
    if kind == 8:
        return [f"{var} = {_ident(s)}({source}, {s.pick(ATTRIBUTES)}={s.between(1, 64)})"]
    if kind == 9:
        return [f"{var} = [x for x in {source} if x.{s.pick(ATTRIBUTES)} {s.pick(('>', '<', '==', '!='))} {s.between(0, 100)}]"]
    return [f"{var} = len({source}) {s.pick(('+', '-', '//', '%'))} {s.between(1, 32)}"]


def _function(s: Stream, indent: str = "", method: bool = False) -> list[str]:
    params = list(dict.fromkeys(s.pick(NOUNS) for _ in range(s.between(1, 3))))
    signature = (["self"] if method else []) + params
    lines = [f"def {_ident(s, s.between(2, 3))}({', '.join(signature)}):"]
    if s.below(3):
        lines.append(f'    """{s.pick(VERBS).capitalize()} the {s.pick(NOUNS)} for the given {params[0]}."""')
    local: list[str] = []
    for _ in range(s.between(1, 5)):
        lines.extend("    " + line for line in _statement(s, params, local))
    lines.append(f"    return {s.pick(local + params)}")
    return [indent + line for line in lines]


def _class(s: Stream) -> list[str]:
    name = _camel(s)
    lines = [f"class {name}:", f'    """{s.pick(NOUNS).capitalize()} {s.pick(NOUNS)} access for the {s.pick(TEAMS)} team."""', ""]
    fields = list(dict.fromkeys(s.pick(ATTRIBUTES) for _ in range(s.between(1, 4))))
    lines.append(f"    def __init__(self, {', '.join(fields)}):")
    lines.extend(f"        self.{field} = {field}" for field in fields)
    for _ in range(s.between(1, 3)):
        lines.append("")
        lines.extend(_function(s, indent="    ", method=True))
    return lines


def _registry(s: Stream) -> list[str]:
    table = s.pick(("ARTIFACT_KEYS", "ARTIFACT_KEYS", "CACHE_KEYS", "SIGNING_KEYS", "ROUTE_TOKENS"))
    prefix = s.pick(("AK", "REC", "KEY", "ART"))
    return [f'{table}["{prefix}-{s.below(10**6):06d}"] = "{_opaque(s)}"' for _ in range(s.between(1, 5))]


def _module(s: Stream) -> list[list[str]]:
    path = f"{s.pick(MODULE_DIRS)}/{s.pick(NOUNS)}_{s.pick(('utils', 'service', 'models', 'tasks', 'views', 'store'))}.py"
    imports = sorted({"import logging"} | {s.pick(IMPORTS) for _ in range(s.between(1, 4))})
    blocks = [[f"# File: {path}", f'"""{s.pick(VERBS).capitalize()} and {s.pick(VERBS)} {s.pick(NOUNS)} records."""', ""]
              + imports + ["", "logger = logging.getLogger(__name__)"]]
    constants = [f"{s.pick(NOUNS).upper()}_{s.pick(ATTRIBUTES).upper()} = {s.between(1, 10_000)}" for _ in range(s.between(0, 3))]
    if constants:
        blocks.append(constants)
    for _ in range(s.between(2, 7)):
        kind = s.below(10)
        blocks.append(_class(s) if kind < 2 else _registry(s) if kind < 4 else _function(s))
    return blocks


def _code_carrier() -> str:
    s = Stream("flag-in-haystack/v4/carrier/code")
    blocks: list[str] = []
    size = 0
    while size < CARRIER_MIN_CHARS:
        for block in _module(s):
            text = "\n".join(block)
            blocks.append(text)
            size += len(text) + 3
    return "\n\n\n".join(blocks) + "\n"


# --------------------------------------------------------------------------
# Table carrier
# --------------------------------------------------------------------------

TABLE_HEADER = "record_id,updated_at,owner,team,region,status,quantity,unit_price,reference_key,note"


def _table_row(s: Stream, record_id: str, reference_key: str) -> str:
    return ",".join(
        (
            record_id,
            f"2026-{s.between(1, 12):02d}-{s.between(1, 28):02d} {s.below(24):02d}:{s.below(60):02d}:{s.below(60):02d}",
            f"{s.pick(FIRST_NAMES)}.{s.pick(LAST_NAMES)}",
            s.pick(TEAMS),
            s.pick(REGIONS),
            s.weighted(STATUSES),
            str(s.between(1, 500)),
            f"{s.below(1_000_000) / 100:.2f}",
            reference_key,
            _phrase(s, 1, 6) if s.below(3) else "",
        )
    )


def _table_carrier() -> str:
    s = Stream("flag-in-haystack/v4/carrier/table")
    lines = [TABLE_HEADER]
    size = len(TABLE_HEADER)
    while size < CARRIER_MIN_CHARS:
        line = _table_row(s, f"R-{s.below(10**7):07d}", _opaque(s))
        lines.append(line)
        size += len(line) + 1
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------
# Log carrier
# --------------------------------------------------------------------------

LOG_EPOCH = (2026, 6, 1)
_DAYS = (31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)


def _timestamp(milliseconds: int) -> str:
    seconds, ms = divmod(milliseconds, 1000)
    minutes, sec = divmod(seconds, 60)
    hours, minute = divmod(minutes, 60)
    days, hour = divmod(hours, 24)
    year, month, day = LOG_EPOCH
    day += days
    while day > _DAYS[month - 1]:
        day -= _DAYS[month - 1]
        month += 1
        if month > 12:
            month, year = 1, year + 1
    return f"{year}-{month:02d}-{day:02d}T{hour:02d}:{minute:02d}:{sec:02d}.{ms:03d}Z"


def _log_message(s: Stream, level: str, service: str) -> list[str]:
    if level == "ERROR":
        error = s.pick(EXCEPTIONS)
        func = _ident(s)
        detail = f"{s.pick(NOUNS)} {_opaque(s, long_share=0)} {s.pick(('not found', 'timed out', 'rejected', 'is locked'))}"
        frames = [
            f'  File "/srv/{service}/{s.pick(MODULE_DIRS)}/{s.pick(NOUNS)}.py", line {s.between(12, 900)}, in {_ident(s)}'
            for _ in range(s.between(2, 4))
        ]
        return [f"unhandled {error} in {func}: {detail}", "Traceback (most recent call last):", *frames, f"{error}: {detail}"]
    if level == "WARN":
        return [s.pick((
            f"upstream {s.pick(HOSTS)}:{s.between(1024, 65535)} timed out after {s.between(200, 30_000)} ms, retry {s.between(1, 5)}/5",
            f"slow query on {_plural(s.pick(NOUNS))} took {s.between(500, 20_000)} ms rows={s.between(0, 10**6)}",
            f"quota for tenant {s.pick(FIRST_NAMES)}-{s.pick(TEAMS)} at {s.between(80, 99)}% of limit",
        ))]
    kind = s.below(8)
    if kind == 0:
        return [f'stored artifact record=REC-{s.below(10**6):06d} artifact_key="{_opaque(s)}"']
    if kind in (1, 2):
        method = s.weighted((("GET", 6), ("POST", 3), ("PUT", 1), ("DELETE", 1)))
        return [
            f"{method} /api/v{s.between(1, 3)}/{_plural(s.pick(NOUNS))}/{s.below(10**6)} status={s.weighted(((200, 30), (201, 4), (204, 3), (304, 2), (404, 2), (409, 1)))} "
            f"duration_ms={s.between(1, 2500)} request_id={_uuid(s)}"
        ]
    if kind == 3:
        return [f"cache {s.pick(('hit', 'hit', 'miss'))} key={s.chars(_HEX, 16)} ttl={s.between(30, 86_400)}s"]
    if kind == 4:
        return [f"session refreshed user={s.pick(FIRST_NAMES)}.{s.pick(LAST_NAMES)} session_id={s.chars(_B64URL, 22)}"]
    if kind == 5:
        return [f"job {_ident(s)} finished rows={s.between(0, 10**6)} elapsed_ms={s.between(5, 600_000)}"]
    if kind == 6:
        return [f'note from {s.pick(FIRST_NAMES)}: "{_phrase(s, 3, 9)}"']
    return [f"query {_plural(s.pick(NOUNS))} returned {s.between(0, 5000)} rows in {s.between(1, 900)} ms"]


def _log_carrier() -> str:
    s = Stream("flag-in-haystack/v4/carrier/log")
    lines: list[str] = []
    size, clock = 0, 0
    while size < CARRIER_MIN_CHARS:
        clock += s.between(0, 2500)
        level = s.weighted(LEVELS)
        service = s.pick(SERVICES)
        message = _log_message(s, level, service)
        entry = [f"{_timestamp(clock)} {level:<5} {service} {message[0]}", *message[1:]]
        lines.extend(entry)
        size += sum(len(line) + 1 for line in entry)
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------
# Prose carrier
# --------------------------------------------------------------------------

PROSE_KEY_FIELDS = (
    ("archive key", 6), ("cache key", 1), ("signing key", 1), ("route token", 1), ("checksum", 1),
)


def _prose_key_sentence(s: Stream) -> str:
    prefix = s.pick(("REC", "AK", "KEY", "ART"))
    return f"The {s.weighted(PROSE_KEY_FIELDS)} for record {prefix}-{s.below(10**6):06d} is {_opaque(s)}."


@lru_cache(maxsize=4)
def prose_carrier(essays: str) -> str:
    """The essays with a background key sentence after every 4-16 sentences."""
    s = Stream("flag-in-haystack/v4/carrier/prose")
    pattern = BOUNDARIES["prose"][0]
    pieces: list[str] = []
    last, countdown = 0, s.between(4, 16)
    for match in pattern.finditer(essays):
        countdown -= 1
        if countdown:
            continue
        pieces += [essays[last:match.end()], " ", _prose_key_sentence(s)]
        last, countdown = match.end(), s.between(4, 16)
    pieces.append(essays[last:])
    return "".join(pieces)


@lru_cache(maxsize=None)
def synthetic_carrier(carrier: str) -> str:
    """The deterministic v4 code, table, or log carrier."""
    builders = {"code": _code_carrier, "table": _table_carrier, "log": _log_carrier}
    if carrier not in builders:
        raise ValueError(f"not a synthetic carrier: {carrier}")
    return builders[carrier]()


# --------------------------------------------------------------------------
# Records and queries
# --------------------------------------------------------------------------

_TIMESTAMP = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{3}Z")


def record_text(case: dict[str, Any], preceding: str = "") -> str:
    """The case's record in carrier syntax. ``preceding`` is the context before it."""
    case_id, target, carrier = str(case["case_id"]), str(case["target"]), str(case["carrier"])
    if carrier == "prose":
        return f"The archive key for record {case_id} is {target}."
    if carrier == "code":
        return f'ARTIFACT_KEYS["{case_id}"] = "{target}"'
    s = Stream(f"flag-in-haystack/v4/record/{case_id}")
    if carrier == "table":
        return _table_row(s, case_id, target)
    if carrier == "log":
        stamps = _TIMESTAMP.findall(preceding[-4000:])
        stamp = stamps[-1] if stamps else _timestamp(0)
        return f'{stamp} INFO  {s.pick(SERVICES)} stored artifact record={case_id} artifact_key="{target}"'
    raise ValueError(f"unknown carrier: {carrier}")


def insert_record(text: str, case: dict[str, Any], position: int) -> str:
    """Insert the record at the first boundary at or after ``position``.

    Depth 0 opens the carrier (after the CSV header). Depth 100, or a position
    with no boundary after it, cuts the carrier at its last boundary and appends
    the record there, so nothing but the query follows it.
    """
    carrier = str(case["carrier"])
    pattern, before, after = BOUNDARIES[carrier]
    depth = float(case["depth_percent"])
    if depth <= 0 and carrier in OPENING_SEPARATORS:
        return record_text(case) + OPENING_SEPARATORS[carrier] + text
    match = pattern.search(text, position) if depth < 100 else None
    if match is None:
        matches = list(pattern.finditer(text))
        if not matches:
            raise ValueError(f"{case['case_id']}: carrier has no record boundary")
        at = matches[-1].end()
        return text[:at] + before + record_text(case, text[:at])
    at = match.end()
    return text[:at] + before + record_text(case, text[:at]) + after + text[at:]


def query_text(case: dict[str, Any]) -> str:
    return QUERY_TEMPLATES[str(case["query_id"])].format(
        case_id=case["case_id"], field=FIELD_PHRASES[str(case["carrier"])]
    )
