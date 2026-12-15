# Contributing to CLAIM

Thank you for your interest in CLAIM!

## Important: Frozen Core Policy

`claim_core.py` and `claim_fast.py` are **frozen at v2.6.1** (see [`aux_files/FREEZE.md`](../aux_files/FREEZE.md)) so all published tables and DOI `10.5281/zenodo.25120855` remain bit-for-bit reproducible.

- **Bug fixes & new features** for CLI, notebooks, documentation, tests, or post-hoc extensions are very welcome.
- **New domains or gate variants** (e.g., code, vision, audio, clustered designs) belong in [`profiles/`](../profiles/) as Tier 1–3 profiles with simulation or ablation evidence—see [`profiles/CLIENT_PROFILE_GUIDE.md`](../profiles/CLIENT_PROFILE_GUIDE.md).
- Any change to `claim_core.py` or `claim_fast.py` requires a version bump (`2.7+`) rather than modifying `v2.6.1` in place.

## Running Tests Locally

```bash
pip install -e ".[dev]"
python -m pytest -q tests
python src/claim_cli.py verify
```
