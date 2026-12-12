# Publish: GitHub, then Zenodo (DOI)

## Before anything (decisions only you can make)
1. **Authors**: replace `TO FILL` in `.zenodo.json`, `CITATION.cff` and `LICENSE` (names, affiliations, optionally ORCID).
2. **Licence**: MIT for code is proposed (matches HypoBench's code licence); confirm, and confirm the documentation licence in `LICENSES.md`. Check your university's IP policy and the model providers' terms for `responses/`.
3. **Double-blind**: a public repo with names breaks anonymity during TMLR review. Either submit with an anonymised mirror (for example anonymous.4open.science) and publish this repo after submission, or accept that reviewers can find it. A Zenodo draft lets you *reserve a DOI before publishing*, so the paper can cite the DOI without revealing the record.

## Route A (recommended): GitHub + Zenodo integration
    git init && git add . && git commit -m "CLAIM v2.6.1"
    git branch -M main
    git remote add origin https://github.com/<you>/claim-gate.git
    git push -u origin main
1. Log in to zenodo.org with GitHub; Account, GitHub, switch ON the `claim-gate` repository.
2. On GitHub create a release with tag `v2.6.1` (title "CLAIM v2.6.1"). Zenodo archives it and mints a version DOI and a concept DOI (the concept DOI always points to the latest version). Metadata comes from `.zenodo.json`.
3. Add the DOI to `CITATION.cff` (`doi:` line), the README badge, and the paper's Reproducibility section; then commit (do not re-tag v2.6.1: a new tag makes a new version).

## Route B: manual Zenodo upload (no GitHub needed)
1. zenodo.org, New upload, upload `claim-gate-v2.6.1-zenodo.zip`. (`.zenodo.json` is only read by the GitHub route, so type the metadata into the form: see `ZENODO_FORM_FIELDS.md`.)
2. Click "Reserve DOI" to get the DOI before publishing, put it in the paper, then Publish.
