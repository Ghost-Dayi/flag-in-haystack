# NVIDIA kvpress adapter

The optional adapters use [NVIDIA kvpress](https://github.com/NVIDIA/kvpress)
press hooks. Core rendering, datasets and scoring remain framework independent.
Run from the repository root. Install into a separate environment:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-kvpress.txt
python -m flag_haystack fetch-prose
```

The dependency file pins the tested upstream source and inference packages.
Install a CUDA-compatible PyTorch build for your machine if the default build
does not match your driver. Model weights are not included; supply a local
model directory or a model ID that you are authorized to access.

## Complete v4 evaluation

```bash
python -m flag_haystack.kvpress_eval \
  --model Qwen/Qwen3-8B --model-arch qwen3 \
  --split v4 --context-length 32000 \
  --receipt data/v4/receipts/qwen3_8b_32k.json \
  --presses full snapkv adakv chunkkv expected_attention \
  --compression-ratios 0.9 --seed 42 \
  --output-dir outputs/qwen3_v4
```

For Llama-3.1-8B-Instruct, use `--model meta-llama/Meta-Llama-3.1-8B-Instruct`,
`--model-arch llama`, and receipt `data/v4/receipts/llama31_8b_instruct_32k.json`.
The receipt must match the tokenizer exactly. Do not use a Llama-3.1 receipt
for a different Llama variant. Model access is subject to its own license.

Omitting `--limit` evaluates all 512 cases. `--limit 32` is an optional,
seeded diagnostic subset, with one case per encoding/carrier stratum; do not
report it as full-v4 performance. The same seed selects the same cases for
both models. Other factors are not fully balanced in this subset.

Press aliases: `full`, `snapkv`, `expected_attention`, `adakv` (AdaKV with
SnapKV), `adakv_expected_attention` (AdaKV with ExpectedAttention and epsilon
0.01), `chunkkv` (ChunkKV with SnapKV and chunk length 20), `streaming_llm`,
`knorm`, `random`, `tova`, `pyramidkv`, `lagkv`, `keydiff`, `compactor`, and
`leverage`. Other exported prefill ScorerPress classes can be named directly
when their default constructor is appropriate. No decoding-compression adapter
is provided. These are the implementations in the pinned kvpress source;
method names do not imply exact reproduction of every original paper setting.

## Protocol

- Greedy generation, at most 128 new tokens; Qwen3 thinking disabled.
- Query-aware prefill: the question is visible during compression. The final
  prompt token is held out to produce logits after cache compression.
- The benchmark renderer applies the chat template once. No second template,
  extra truncation or answer extraction is applied. Original RoPE positions
  continue after compression.
- `--compression-ratios 0.9` means **remove 90%, retain about 10%** of prefill
  entries. Actual retained counts are recorded by layer; decode tokens grow
  the cache after prefill. Budgets are not constant during decoding.
- AdaKV's upstream implementation masks per-head entries while retaining
  physical storage. Effective retention and physical cache size are reported
  separately; masking is not a physical memory reduction.
- ESR, strict output, character accuracy, and factor marginals use the official
  scorer. ESR does not independently measure target-token retention.

Output directories must be new. Add `--resume` to an identical command to
resume a recorded run. The adapter checks configuration, dataset, source
hashes, package versions and receipts, skips validated completed IDs, and
repairs a torn final JSONL write. Changes to model path, environment or
source require a separate output directory. For external model IDs, pin or
cache the exact model revision yourself and record its identity.

## Batching

```bash
python -m flag_haystack.kvpress_batch_eval \
  --model Qwen/Qwen3-8B --model-arch qwen3 \
  --receipt data/v4/receipts/qwen3_8b_32k.json \
  --presses snapkv --compression-ratios 0.9 \
  --batch-size 4 --output-dir outputs/qwen3_v4_batched
```

Only identical prompt lengths share a batch, with no padding or prompt changes.
OOM halves a batch. Actual batch sizes and batch wall times are logged.
ChunkKV and stochastic methods use the single-case path. Choose a batch cap
from measurements on your own hardware; mixed prompt lengths and shared GPUs
can reduce throughput. Timings from different hardware are not controlled
performance comparisons. Batched BF16 kernels can differ numerically from
single-case execution even under greedy decoding; preserve the execution
policy in result provenance.

Single-case runs derive seeds per case/method. Batched runs derive seeds
from the case IDs in a batch; changing grouping or OOM splitting can change
random draws. Do not combine these execution policies as an identical-seed
replicate. A stochastic method in the batched entry point still has its own
recorded seed policy.

## Tests

```bash
python -m unittest discover -s tests
```

Optional CUDA tests compare tiny Llama/Qwen generation against Transformers
and upstream kvpress, and compare supported deterministic batched methods to
individual inference. No model weights or inference results are fabricated.
