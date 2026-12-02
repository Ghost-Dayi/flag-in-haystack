"""Flag-in-Haystack case design, payload encodings, carrier loading and scoring."""

from __future__ import annotations

import base64
import hashlib
import json
import uuid
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence

SOURCE_BYTES = 32
SOURCE_BITS = SOURCE_BYTES * 8
ENCODINGS = (
    "hex_lower",
    "hex_grouped_upper",
    "base32",
    "base64url",
    "base58",
    "base85",
    "decimal",
    "uuid_pair",
)
LEXICAL_ENCODINGS = ("word_sequence", "hex_lower")
# 256 words, 8 bits each: a 256-bit source is written as 32 space-separated words.
LEXICAL_WORDS = (
    "animal", "apple", "arrow", "autumn", "badge", "banana", "basket", "beach", "bell", "berry",
    "bicycle", "blanket", "bottle", "bread", "brick", "bridge", "brush", "bucket", "butter", "button",
    "cabin", "cable", "camera", "candle", "canoe", "canvas", "carpet", "carrot", "castle", "cattle",
    "cedar", "chair", "chalk", "cheese", "cherry", "chest", "circle", "clock", "cloud", "coffee",
    "coin", "comet", "copper", "corn", "cotton", "cradle", "crayon", "cricket", "crystal", "cup",
    "curtain", "daisy", "desert", "diamond", "dolphin", "door", "dragon", "drum", "eagle", "engine",
    "falcon", "feather", "fence", "field", "finger", "flame", "flower", "forest", "fountain", "fox",
    "garden", "garlic", "gate", "ginger", "glove", "goat", "grape", "grass", "guitar", "hammer",
    "harbor", "hat", "hazel", "helmet", "honey", "horse", "island", "ivory", "jacket", "jelly",
    "jungle", "kettle", "key", "kitten", "ladder", "lake", "lamp", "lantern", "leaf", "lemon",
    "letter", "lily", "lion", "lizard", "magnet", "maple", "marble", "meadow", "melon", "mirror",
    "monkey", "moon", "mountain", "mouse", "needle", "nest", "night", "noodle", "ocean", "olive",
    "onion", "orange", "orchard", "otter", "owl", "paddle", "paint", "palace", "panda", "paper",
    "parrot", "peach", "pearl", "pencil", "pepper", "piano", "pillow", "pine", "planet", "plum",
    "pocket", "pond", "potato", "puzzle", "quilt", "rabbit", "radio", "rain", "river", "robin",
    "rocket", "rose", "saddle", "salmon", "sand", "scarf", "seed", "shadow", "shell", "shore",
    "silver", "sky", "sled", "snow", "sock", "spoon", "spring", "squirrel", "stamp", "star",
    "stone", "straw", "stream", "sugar", "summer", "sun", "swan", "table", "tiger", "timber",
    "tomato", "tower", "train", "tree", "trumpet", "tulip", "turtle", "umbrella", "valley", "velvet",
    "violin", "wagon", "walnut", "water", "whale", "wheat", "whistle", "window", "winter", "wolf",
    "wool", "yarn", "zebra", "anchor", "bamboo", "beacon", "cactus", "canyon", "clover", "coral",
    "cobra", "dune", "ember", "fern", "fig", "frost", "glacier", "hawk", "heron", "iris",
    "jade", "kayak", "kiwi", "lagoon", "lotus", "mango", "mint", "moss", "oak", "oyster",
    "pebble", "plaza", "prism", "quartz", "reef", "ribbon", "sapphire", "spruce", "summit", "thistle",
    "thunder", "tunnel", "vine", "walrus", "willow", "acorn", "almond", "apron", "basil", "beetle",
    "biscuit", "blossom", "bonnet", "cabbage", "camel", "cinnamon",
)
CARRIERS = ("prose", "code", "table", "log")
QUERY_IDS = ("direct", "field", "verbatim", "audit")
DEPTHS = (0, 10, 25, 40, 60, 75, 90, 100)
BLOCK_SIZE = len(ENCODINGS) * len(CARRIERS) * len(QUERY_IDS)
BASE58_ALPHABET = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz"
MIN_CARRIER_CHARS = 500_000

ORIGIN_IMPORTED = "v3_archive"
ORIGIN_FRESH = "fresh_csprng"

@dataclass(frozen=True)
class SplitSpec:
    """Design of the benchmark split.

    Each replicate is a full 8 x 4 x 4 (encoding x carrier x query) block.
    Depth index = (encoding + 2 * carrier + query + offset[replicate]) mod 8.
    """

    version: str
    protocol_id: str
    id_prefix: str
    depth_offsets: tuple[int, ...] = (0,)
    encodings: tuple[str, ...] = ENCODINGS

    @property
    def replicates(self) -> int:
        return len(self.depth_offsets)

    @property
    def case_count(self) -> int:
        return self.replicates * BLOCK_SIZE


V4 = SplitSpec("v4", "flag_in_haystack_v4", "FIH4-", (0, 1, 4, 5))
SPECS = {"v4": V4}

BASE_KEYS = frozenset(
    {
        "protocol_id", "case_id", "case_index",
        "encoding", "encoding_index", "carrier", "carrier_index",
        "query_id", "query_index", "depth_percent",
        "source_bits", "source_hex", "source_sha256",
        "target", "target_chars", "target_sha256",
    }
)
V4_KEYS = BASE_KEYS | {"replicate", "origin", "v3_case_id"}


def keys_for(spec: "SplitSpec") -> frozenset[str]:
    return V4_KEYS


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))


def sha256_file(path: Path) -> str:
    return sha256_bytes(Path(path).read_bytes())


# --------------------------------------------------------------------------
# Payload encodings
# --------------------------------------------------------------------------


def _base58_encode(source: bytes) -> str:
    value = int.from_bytes(source, "big")
    encoded = ""
    while value:
        value, remainder = divmod(value, 58)
        encoded = BASE58_ALPHABET[remainder] + encoded
    leading_zeros = len(source) - len(source.lstrip(b"\x00"))
    return "1" * leading_zeros + encoded if leading_zeros or encoded else "1"


def _base58_decode(encoded: str) -> bytes:
    value = 0
    for char in encoded:
        value = value * 58 + BASE58_ALPHABET.index(char)
    leading_zeros = len(encoded) - len(encoded.lstrip("1"))
    body_length = max(0, (value.bit_length() + 7) // 8)
    body = value.to_bytes(body_length, "big") if body_length else b""
    decoded = b"\x00" * leading_zeros + body
    if len(decoded) > SOURCE_BYTES:
        raise ValueError("Base58 payload exceeds the 32-byte source width")
    return decoded.rjust(SOURCE_BYTES, b"\x00")


def encode_payload(source: bytes, encoding: str) -> str:
    if len(source) != SOURCE_BYTES:
        raise ValueError(f"expected {SOURCE_BYTES} source bytes, found {len(source)}")
    if encoding == "hex_lower":
        return source.hex()
    if encoding == "hex_grouped_upper":
        upper = source.hex().upper()
        return "-".join(upper[index : index + 8] for index in range(0, len(upper), 8))
    if encoding == "base32":
        return base64.b32encode(source).decode("ascii").rstrip("=")
    if encoding == "base64url":
        return base64.urlsafe_b64encode(source).decode("ascii").rstrip("=")
    if encoding == "base58":
        return _base58_encode(source)
    if encoding == "base85":
        return base64.b85encode(source).decode("ascii")
    if encoding == "decimal":
        return f"{int.from_bytes(source, 'big'):078d}"
    if encoding == "uuid_pair":
        return f"{uuid.UUID(bytes=source[:16])}~{uuid.UUID(bytes=source[16:])}"
    if encoding == "word_sequence":
        return " ".join(LEXICAL_WORDS[byte] for byte in source)
    raise ValueError(f"unknown payload encoding: {encoding}")


def decode_payload(encoded: str, encoding: str) -> bytes:
    if encoding in {"hex_lower", "hex_grouped_upper"}:
        decoded = bytes.fromhex(encoded.replace("-", ""))
    elif encoding == "base32":
        decoded = base64.b32decode(encoded + "=" * (-len(encoded) % 8))
    elif encoding == "base64url":
        decoded = base64.urlsafe_b64decode(encoded + "=" * (-len(encoded) % 4))
    elif encoding == "base58":
        decoded = _base58_decode(encoded)
    elif encoding == "base85":
        decoded = base64.b85decode(encoded)
    elif encoding == "decimal":
        decoded = int(encoded).to_bytes(SOURCE_BYTES, "big")
    elif encoding == "uuid_pair":
        first, second = encoded.split("~", maxsplit=1)
        decoded = uuid.UUID(first).bytes + uuid.UUID(second).bytes
    elif encoding == "word_sequence":
        decoded = bytes(LEXICAL_WORDS.index(word) for word in encoded.split(" "))
    else:
        raise ValueError(f"unknown payload encoding: {encoding}")
    if len(decoded) != SOURCE_BYTES:
        raise ValueError(f"decoded {len(decoded)} bytes for {encoding}, expected {SOURCE_BYTES}")
    return decoded


# --------------------------------------------------------------------------
# Case design
# --------------------------------------------------------------------------


def case_id_for(spec: SplitSpec, index: int) -> str:
    return f"{spec.id_prefix}{index:03d}"


def depth_for(spec: SplitSpec, encoding_index: int, carrier_index: int, query_index: int, replicate: int) -> int:
    offset = spec.depth_offsets[replicate]
    return DEPTHS[(encoding_index + 2 * carrier_index + query_index + offset) % len(DEPTHS)]


def iter_design(spec: SplitSpec) -> Iterator[tuple[int, int, int, int, int]]:
    """Yield (replicate, encoding_index, carrier_index, query_index, depth_percent) in case order."""
    for replicate in range(spec.replicates):
        for encoding_index in range(len(spec.encodings)):
            for carrier_index in range(len(CARRIERS)):
                for query_index in range(len(QUERY_IDS)):
                    depth = depth_for(spec, encoding_index, carrier_index, query_index, replicate)
                    yield replicate, encoding_index, carrier_index, query_index, depth


def build_cases(
    spec: SplitSpec,
    sources: Iterable[bytes],
    origins: Sequence[str] | None = None,
    provenance_ids: Sequence[str | None] | None = None,
) -> list[dict[str, Any]]:
    source_list = list(sources)
    if len(source_list) != spec.case_count:
        raise ValueError(f"expected {spec.case_count} sources, found {len(source_list)}")
    cases = []
    for index, (replicate, e, c, q, depth) in enumerate(iter_design(spec)):
        source = source_list[index]
        encoding = spec.encodings[e]
        target = encode_payload(source, encoding)
        case: dict[str, Any] = {
            "protocol_id": spec.protocol_id,
            "case_id": case_id_for(spec, index),
            "case_index": index,
            "encoding": encoding,
            "encoding_index": e,
            "carrier": CARRIERS[c],
            "carrier_index": c,
            "query_id": QUERY_IDS[q],
            "query_index": q,
            "depth_percent": depth,
            "source_bits": SOURCE_BITS,
            "source_hex": source.hex(),
            "source_sha256": sha256_bytes(source),
            "target": target,
            "target_chars": len(target),
            "target_sha256": sha256_text(target),
        }
        case["replicate"] = replicate
        case["origin"] = origins[index] if origins is not None else ORIGIN_FRESH
        case["v3_case_id"] = provenance_ids[index] if provenance_ids is not None else None
        cases.append(case)
    validate_cases(cases, spec)
    return cases


def load_cases(path: Path) -> list[dict[str, Any]]:
    rows = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_number}: expected a JSON object")
            rows.append(row)
    return rows


def write_cases(path: Path, cases: list[dict[str, Any]]) -> None:
    text = "".join(json.dumps(case, sort_keys=True, separators=(",", ":")) + "\n" for case in cases)
    Path(path).write_text(text, encoding="utf-8")


def spec_for_cases(cases: list[dict[str, Any]]) -> SplitSpec:
    if not cases:
        raise ValueError("case list is empty")
    protocol_id = cases[0].get("protocol_id")
    for spec in SPECS.values():
        if spec.protocol_id == protocol_id:
            return spec
    raise ValueError(f"unknown protocol ID: {protocol_id!r}")


def validate_cases(cases: list[dict[str, Any]], spec: SplitSpec | None = None) -> SplitSpec:
    """Check structure, reversibility, design, and depth balance. Returns the spec."""
    spec = spec or spec_for_cases(cases)
    if len(cases) != spec.case_count:
        raise ValueError(f"expected {spec.case_count} cases, found {len(cases)}")
    expected_keys = keys_for(spec)
    sources_per_case = 1
    for name, expected in (("case_id", 1), ("target", 1), ("source_hex", sources_per_case)):
        if len({str(case.get(name)) for case in cases}) != spec.case_count // expected:
            raise ValueError(f"{name} values are not unique")

    for index, (case, (replicate, e, c, q, depth)) in enumerate(zip(cases, iter_design(spec))):
        label = str(case.get("case_id", f"row {index}"))
        if set(case) != expected_keys:
            raise ValueError(f"{label}: unexpected fields {sorted(set(case) ^ expected_keys)}")
        if case["protocol_id"] != spec.protocol_id:
            raise ValueError(f"{label}: wrong protocol ID")
        if case["case_index"] != index or case["case_id"] != case_id_for(spec, index):
            raise ValueError(f"{label}: case ID or index out of order")
        design = (spec.encodings[e], e, CARRIERS[c], c, QUERY_IDS[q], q)
        actual = (
            case["encoding"], case["encoding_index"], case["carrier"],
            case["carrier_index"], case["query_id"], case["query_index"],
        )
        if actual != design:
            raise ValueError(f"{label}: factor assignment does not follow the design order")
        if case["depth_percent"] != depth:
            raise ValueError(f"{label}: depth assignment mismatch")
        source = bytes.fromhex(str(case["source_hex"]))
        if len(source) != SOURCE_BYTES or case["source_bits"] != SOURCE_BITS:
            raise ValueError(f"{label}: wrong source width")
        if sha256_bytes(source) != case["source_sha256"]:
            raise ValueError(f"{label}: source hash mismatch")
        target = str(case["target"])
        if decode_payload(target, case["encoding"]) != source:
            raise ValueError(f"{label}: target is not a reversible encoding of the source")
        if case["target_chars"] != len(target) or sha256_text(target) != case["target_sha256"]:
            raise ValueError(f"{label}: target metadata mismatch")
        if case["replicate"] != replicate:
            raise ValueError(f"{label}: replicate mismatch")
        if case["origin"] == ORIGIN_IMPORTED:
            source_id = case["v3_case_id"]
            if replicate != 0 or not isinstance(source_id, str) or not source_id.startswith("HEN128-"):
                raise ValueError(f"{label}: invalid source provenance")
        elif case["origin"] == ORIGIN_FRESH:
            if case["v3_case_id"] is not None:
                raise ValueError(f"{label}: fresh case must not carry a v3_case_id")
        else:
            raise ValueError(f"{label}: unknown origin {case['origin']!r}")

    _validate_balance(cases, spec)
    return spec


def _check_uniform(counter: Counter, expected: int, label: str) -> None:
    if counter != Counter({depth: expected for depth in DEPTHS}):
        raise ValueError(f"depth imbalance for {label}: {dict(sorted(counter.items()))}")


def _validate_balance(cases: list[dict[str, Any]], spec: SplitSpec) -> None:
    per_depth = spec.case_count // len(DEPTHS)
    _check_uniform(Counter(case["depth_percent"] for case in cases), per_depth, "all cases")
    for field, levels in (("encoding", spec.encodings), ("carrier", CARRIERS), ("query_id", QUERY_IDS)):
        for level in levels:
            counts = Counter(case["depth_percent"] for case in cases if case[field] == level)
            _check_uniform(counts, per_depth // len(levels), f"{field}={level}")
    for replicate in range(spec.replicates if spec.replicates > 1 else 0):
        counts = Counter(case["depth_percent"] for case in cases if case["replicate"] == replicate)
        _check_uniform(counts, BLOCK_SIZE // len(DEPTHS), f"replicate={replicate}")
    for first, second in (("encoding", "carrier"), ("encoding", "query_id"), ("carrier", "query_id")):
        cells: dict[tuple[str, str], Counter] = {}
        for case in cases:
            cells.setdefault((case[first], case[second]), Counter())[case["depth_percent"]] += 1
        for key, counts in cells.items():
            _check_uniform(counts, sum(counts.values()) // len(DEPTHS), f"{first},{second}={key}")


# --------------------------------------------------------------------------
# Prose carrier
# --------------------------------------------------------------------------


def repeat_to_minimum(text: str, minimum: int = MIN_CARRIER_CHARS) -> str:
    if not text:
        raise ValueError("carrier source is empty")
    repetitions = max(1, minimum // len(text) + 1)
    return (text.rstrip() + "\n") * repetitions


def load_prose_carrier(prose_dir: Path, manifest_path: Path) -> str:
    """Read and verify the externally acquired prose essays; return the joined text.

    Only the files listed in the manifest are read; other files in the directory
    are ignored. Files are read with universal newlines, so LF and CRLF copies
    of an essay are equivalent; ``text_sha256`` hashes the text after that step.
    """
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    texts = []
    for entry in sorted(manifest["files"], key=lambda item: item["name"]):
        path = Path(prose_dir) / entry["name"]
        if not path.is_file():
            raise ValueError(f"prose carrier file missing: {path}")
        text = path.read_text(encoding="utf-8")
        if sha256_text(text) != entry["text_sha256"]:
            raise ValueError(f"prose carrier hash mismatch: {entry['name']}")
        texts.append(text)
    joined = "\n\n".join(texts).rstrip() + "\n"
    if sha256_text(joined) != manifest["combined_carrier_sha256"]:
        raise ValueError("combined prose carrier hash mismatch")
    return joined








# --------------------------------------------------------------------------
# Scoring
# --------------------------------------------------------------------------


def score_output(raw_output: str, target: str) -> dict[str, Any]:
    """Exact span recovery, strict-output exactness, and full-output character accuracy."""
    stripped = raw_output.strip()
    denominator = max(len(stripped), len(target), 1)
    matches = sum(left == right for left, right in zip(stripped, target))
    prefix = 0
    for left, right in zip(stripped, target):
        if left != right:
            break
        prefix += 1
    return {
        "exact_span_recovery": target in raw_output,
        "strict_output_exact": stripped == target,
        "char_accuracy": matches / denominator,
        "prefix_match_chars": prefix,
    }
