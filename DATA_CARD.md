# Data card

## Task

Recover a single opaque value exactly from a long context. Each target is a
reversible encoding of 256 random bits and appears exactly once in its prompt.
Blind guessing is negligible. Recovery measures access to that value, not a
particular internal storage mechanism.

## Dataset

The public split contains 512 cases in a full product of 8 encodings,
4 carriers, 4 query forms and 4 replicates:

- Encodings: lowercase hex, grouped uppercase hex, Base32, Base64url,
  Base58, Base85, 78-digit decimal and UUID pairs.
- Carriers: prose, generated source code, CSV tables and service logs.
- Query forms: direct lookup, field lookup, verbatim copy and audit lookup.
- Depths: 0, 10, 25, 40, 60, 75, 90 and 100 percent.

Depth index is `(encoding + 2 * carrier + query + offset[replicate]) mod 8`,
with offsets `(0, 1, 4, 5)`. There are 64 cases at each depth. Depth is balanced
within each replicate, factor level and two-factor cell. Each three-factor
cell appears at four different depths.

Case IDs are `FIH4-000` through `FIH4-511`; the machine-readable protocol ID
is `flag_in_haystack_v4`. The frozen cases SHA-256 is
`8e74c8d4248423857ccc60cb1dc603ffdc2e661abdbb14dcea3f41645b0b9950`.

## Carriers and insertion

Prose uses 49 Paul Graham essays obtained from a pinned upstream commit listed
in `data/prose_carrier_manifest.json`. They are not bundled. Background
key/value sentences are inserted after every 4–16 sentences. Code, tables and
logs are generated from fixed-seed SHA-256 counter streams. Background values
include full-length encodings, shorter key-like strings and word phrases.
Each carrier is pinned by hash in the dataset manifest.

Records use the surrounding syntax: an archive-key sentence, an ARTIFACT_KEYS
assignment, a CSV row or an artifact-key log entry. Queries name the record ID
and field. The record is inserted at the first appropriate sentence, block,
row or log-entry boundary at or after the nominal depth. At depth 0 it opens
the carrier (after the CSV header); at depth 100 it closes the carrier.

The carrier is tokenized and cut to the requested budget minus record tokens
and a 128-token reserve. The query and chat template are then applied. Rendering
fails unless the target occurs exactly once. Prompt bytes are tokenizer and
chat-template specific; the supplied receipts pin 32K construction for three
tokenizers. The construction budget is not an exact rendered token count.

## Record schema

| Fields | Meaning |
|---|---|
| `protocol_id` | Protocol identifier |
| `case_id`, `case_index` | Stable case identity and position |
| `encoding`, `carrier`, `query_id`, corresponding `_index` fields | Factor levels |
| `depth_percent`, `replicate` | Placement and replicate |
| `source_bits`, `source_hex`, `source_sha256` | Canonical random source |
| `target`, `target_chars`, `target_sha256` | Expected text and integrity metadata |
| `origin`, `v3_case_id` | Immutable source-provenance bookkeeping retained in the frozen records |

The source values are generated evaluation payloads, not credentials, personal
data or operational secrets. The `fresh_csprng` origin group contains 384
cases. Report source-origin marginals as well as the aggregate rather than
assuming the origin groups are independent datasets.

## Metrics and recommended protocol

Use greedy decoding capped at 128 new tokens, and score the raw response:

- ESR: case-sensitive target substring recovery, the primary metric.
- Strict output: exact equality after stripping surrounding whitespace.
- Character accuracy: aligned matches over the longer of stripped output and target.

No answer extraction or normalization is applied. Reports include factor,
depth, replicate and origin marginals. For comparisons, fix case IDs, tokenizer,
context budget, template policy, decode cap and scoring. Report actual KV
budgets and whether compression sees the question. Source labels are opaque
provenance metadata; scoring does not require an external dataset.

## Limitations and intended use

This is a focused diagnostic for exact evidence recovery, not a general
measure of reasoning, multi-hop retrieval, aggregation or generation quality.
Synthetic carriers use fixed vocabularies and templates. Breakdown cells are
small and do not support precise method rankings on their own. Paired method
comparisons should account for shared cases, carriers and templates.

Public payloads may enter training corpora. Private payload generation reduces
exposure to published answers but retains the carrier/query design. Do not use
evaluation cases for training, model selection or tuning. A decoding cap may
truncate answers for some tokenizers and should be reported when relevant.
Successful recovery alone does not prove token retention at every layer or
head. Effective cache masking and physical cache compaction are different.

## Rights

Benchmark-owned data is CC BY 4.0; code is MIT. External prose is not included
and retains its rightsholder's rights. See LICENSE-DATA and THIRD_PARTY_NOTICES.md.
