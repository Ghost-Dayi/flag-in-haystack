# Full-v4 reference results

Snapshot: 2026-12-02. Only complete 512-case runs are included. This is an incomplete reference snapshot, not a final leaderboard.

32K construction budget, BF16/SDPA, greedy decoding capped at 128 new tokens, query-aware prefill. Qwen3 thinking disabled. Compression ratio 0.9 removes 90% of prefill entries. Full-cache runs remove none. See each configuration.json for hardware, package versions and execution policy. No controlled throughput comparison is claimed.

| Model | Method | Cases | ESR | Strict output |
|---|---|---:|---:|---:|
| Qwen/Qwen3-8B | full | 512 | 474/512 (92.58%) | 301/512 (58.79%) |
| Qwen/Qwen3-8B | snapkv | 512 | 78/512 (15.23%) | 54/512 (10.55%) |
| Qwen/Qwen3-8B | adakv | 512 | 77/512 (15.04%) | 53/512 (10.35%) |
| Qwen/Qwen3-8B | chunkkv | 512 | 168/512 (32.81%) | 117/512 (22.85%) |
| Qwen/Qwen3-8B | expected_attention | 512 | 1/512 (0.20%) | 1/512 (0.20%) |
| Qwen/Qwen3-8B | knorm | 512 | 0/512 (0.00%) | 0/512 (0.00%) |
| Qwen/Qwen3-8B | tova | 512 | 6/512 (1.17%) | 5/512 (0.98%) |
| meta-llama/Meta-Llama-3.1-8B-Instruct | full | 512 | 476/512 (92.97%) | 350/512 (68.36%) |
| meta-llama/Meta-Llama-3.1-8B-Instruct | snapkv | 512 | 83/512 (16.21%) | 65/512 (12.70%) |
| meta-llama/Meta-Llama-3.1-8B-Instruct | adakv | 512 | 78/512 (15.23%) | 58/512 (11.33%) |
| meta-llama/Meta-Llama-3.1-8B-Instruct | expected_attention | 512 | 6/512 (1.17%) | 5/512 (0.98%) |
| meta-llama/Meta-Llama-3.1-8B-Instruct | knorm | 512 | 18/512 (3.52%) | 11/512 (2.15%) |
| meta-llama/Meta-Llama-3.1-8B-Instruct | tova | 512 | 18/512 (3.52%) | 16/512 (3.12%) |

## Configurations not included

These configurations had no completed inference artifact when this snapshot was prepared. They are not assigned zero scores.

- Qwen/Qwen3-8B / streaming_llm
- Qwen/Qwen3-8B / random
- Qwen/Qwen3-8B / pyramidkv
- Qwen/Qwen3-8B / lagkv
- Qwen/Qwen3-8B / keydiff
- Qwen/Qwen3-8B / compactor
- Qwen/Qwen3-8B / leverage
- meta-llama/Meta-Llama-3.1-8B-Instruct / chunkkv
- meta-llama/Meta-Llama-3.1-8B-Instruct / streaming_llm
- meta-llama/Meta-Llama-3.1-8B-Instruct / random
- meta-llama/Meta-Llama-3.1-8B-Instruct / pyramidkv
- meta-llama/Meta-Llama-3.1-8B-Instruct / lagkv
- meta-llama/Meta-Llama-3.1-8B-Instruct / keydiff
- meta-llama/Meta-Llama-3.1-8B-Instruct / compactor
- meta-llama/Meta-Llama-3.1-8B-Instruct / leverage

## Interpretation and reproduction

ESR is case-sensitive substring recovery from the raw answer. Strict output requires equality after stripping surrounding whitespace. Character accuracy and origin/factor marginals are available in each scores.json. Report the fresh_csprng and other source-origin marginals separately.

AdaKV uses upstream head masking: an effective 10% KV budget does not imply a physically compact 10% cache. Methods use pinned upstream defaults; see ../docs/kvpress.md for exact wrapper settings and protocol.

Run `python results/rebuild.py` to regenerate all scores and this table; add `--check` to check without rewriting. Regeneration needs no model, GPU, network or prose. Re-running inference additionally requires model weights, tokenizer, prose and the optional dependencies. Published configurations do not record a weight revision that the original run did not record.

The source answers were preserved exactly. Only IDs and raw predictions are distributed; private paths, process IDs, raw logs, prompt bodies and environment locations are excluded. Original artifact hashes remain in configuration.json as opaque provenance identifiers.
