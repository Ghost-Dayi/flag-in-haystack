# Contributing

Keep the frozen cases, manifests and receipts unchanged.
New dataset designs should use new protocol/split identifiers, without replacing
published payloads or selecting cases based on model results. New private
splits can be generated with the existing CLI.

Run core tests and validation from the repository root:

```bash
python -m unittest discover -s tests
python scripts/validate_release.py
```

After intentional changes to release files, regenerate scores if relevant,
then refresh the checksum inventory and review the resulting diff:

```bash
python results/rebuild.py
python scripts/validate_release.py --write-checksums
python scripts/validate_release.py
```

Raw published predictions are immutable evidence. Do not edit them to improve
a score, normalize answers or mix incomplete runs into a complete result.
Add new runs under separate directories, with model/tokenizer identity,
execution policy and complete official score reports. Never include credentials,
private paths, model weights, third-party prose or full prompts in a contribution.
GPU integration tests are optional dependencies and should be identified as
such when reporting test coverage.
