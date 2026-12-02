# Flag-in-Haystack

A long-context benchmark for **exact recovery of a single low-redundancy span**.
Each case inserts one opaque value, representing 256 random bits, exactly once
into a long carrier and asks the model to copy it verbatim.

The dataset contains **512 cases**: 8 encodings × 4 carriers × 4 query forms ×
4 replicates. Carriers are prose, source code, CSV tables and service logs;
they contain distracting key-like values. The primary metric is exact span
recovery (ESR), measured on the raw model response.

See [DATA_CARD.md](DATA_CARD.md) for the design, schema and limitations, and
[reference results](results/README.md) for completed full-dataset runs.

## Requirements

Python 3.10+ for generation, verification and scoring, with no installation
step or third-party dependencies. Run commands from this checkout.
Rendering prompts additionally needs a fast tokenizer:

```bash
pip install transformers
```

An optional [NVIDIA kvpress adapter](docs/kvpress.md) supports model inference
and cache compression. It has its own pinned dependency file and environment.

## Get the carrier and verify

The prose carrier uses 49 Paul Graham essays from
[LLMTest_NeedleInAHaystack](https://github.com/gkamradt/LLMTest_NeedleInAHaystack).
The essays are not distributed here. The downloader uses a pinned source
commit and verifies the text hashes in [the carrier manifest](data/prose_carrier_manifest.json).

```bash
python -m flag_haystack fetch-prose
python -m flag_haystack verify
```

Use `--prose-dir DIR` with `verify` or `materialize` for an existing copy.
Only listed essay files are read; LF and CRLF are accepted. Code, table and
log carriers are generated deterministically. Without prose, `verify` checks
the dataset, receipts and synthetic carriers, and reports prose as unchecked.

## Render prompts

```bash
python -m flag_haystack materialize \
  --tokenizer meta-llama/Meta-Llama-3.1-8B-Instruct --model-arch llama \
  --receipt data/v4/receipts/llama31_8b_instruct_32k.json \
  --output outputs/prompts.jsonl
```

The default split is `v4`, with a 32,000-token construction budget. Each line
contains the case ID, prompt, answer and metadata. The chat template is already
applied; do not apply it again. `--model-arch qwen3` disables thinking mode.
The actual prompt token count is recorded and need not equal the budget.

Receipts in `data/v4/receipts/` pin exact prompts for Llama-3.1-8B-Instruct,
Mistral-7B-Instruct-v0.2 and Qwen3-8B at 32K. A receipt mismatch fails rather
than silently changing prompts. For a new tokenizer or context length, use
`--write-receipt FILE --tokenizer-id ORG/MODEL` to create your own receipt.

## Run a model and score

Use greedy decoding, at most 128 new tokens and no answer extraction. Bring
your own inference loop or use the optional kvpress adapter. Write one raw
response per case:

```json
{"id": "FIH4-000", "prediction": "the raw generated response"}
```

```bash
python -m flag_haystack score predictions.jsonl --output scores.json
```

- **ESR:** the target occurs as a case-sensitive substring of the raw response.
- **Strict output:** the whitespace-stripped response equals the target.
- **Character accuracy:** position-wise matches divided by the longer of the
  stripped response and target.

No case folding, normalization or answer extraction is used. Reports include
encoding, carrier, query, depth, replicate and source-origin marginals.
Incomplete predictions are refused unless `--allow-subset` is explicitly set.

## Private evaluation data

Published payloads may enter training corpora. Generate private payloads to
reduce exposure to the public cases; carriers and query templates still share
the same design.

```bash
python -m flag_haystack generate --output-dir private_split
python -m flag_haystack materialize --split private_split \
  --tokenizer Qwen/Qwen3-8B --model-arch qwen3 --output outputs/private_prompts.jsonl
python -m flag_haystack score private_predictions.jsonl --split private_split
```

The public and private splits are for evaluation. Do not use them for training,
checkpoint selection, early stopping, threshold tuning or prompt revision.

## Reproduce reference scores

Only complete 512-case runs are included in the result snapshot. Configurations
without complete evidence are listed as omitted, not assigned zero scores.

```bash
python results/rebuild.py
python results/rebuild.py --check
```

Raw responses are preserved; public configurations omit private environment
information. Regenerating scores needs no GPU, model, tokenizer, prose or
network. It checks scoring consistency, not independent inference reproduction.
ESR alone does not establish which cache entries were retained.

## Tests and integrity

```bash
python -m unittest discover -s tests
python scripts/validate_release.py
```

Optional GPU tests run when kvpress and CUDA are available. CI runs core tests
and validation without model weights or network access. `SHA256SUMS` inventories
the distributed files; [CONTRIBUTING.md](CONTRIBUTING.md) explains how to refresh
it after intentional changes.

## License

Code: MIT ([LICENSE](LICENSE)). Benchmark-owned data and reference result data:
CC BY 4.0 ([LICENSE-DATA](LICENSE-DATA)). Prose essays, dependencies and model
resources retain their own rights; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
