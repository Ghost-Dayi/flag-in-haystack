# Third-party notices

## Prose carrier

The prose carrier references 49 Paul Graham essays as packaged by
[gkamradt/LLMTest_NeedleInAHaystack](https://github.com/gkamradt/LLMTest_NeedleInAHaystack),
pinned at commit `78774ab3e2ce64051713ca784d521ac4df5ac64e`.
Only filenames, text digests and source metadata are included. The essays are
not bundled and are excluded from the benchmark's MIT and CC BY 4.0 licenses.
Rights in the essays remain with their respective rightsholder. The upstream
software license must not be assumed to license every third-party text.
`fetch-prose` obtains the pinned source for local use. Do not redistribute
fetched prose or rendered prompts containing it as benchmark-owned data.

## Optional inference dependencies

NVIDIA kvpress is an external Apache-2.0 dependency, installed from a pinned
upstream revision. Its source is not vendored in this release. Transformers,
PyTorch and other packages retain their own licenses. Model weights,
tokenizers and model access credentials are not included. Model IDs in the
documentation identify independently obtained resources; follow their access
conditions and licenses.
