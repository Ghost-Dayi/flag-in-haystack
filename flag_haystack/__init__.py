"""Flag-in-Haystack: exact recovery of a single opaque payload from a long context."""

from flag_haystack.protocol import (
    SPECS,
    V4,
    decode_payload,
    encode_payload,
    load_cases,
    score_output,
    validate_cases,
)

__all__ = [
    "SPECS",
    "V4",
    "decode_payload",
    "encode_payload",
    "load_cases",
    "score_output",
    "validate_cases",
]
