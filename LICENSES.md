# What is under which licence
- Code (`claim_core.py`, `claim_fast.py`, `sims/`, `profiles/`, `tests/`, `hb_loader.py`, `reproduce.sh`, `reproduce_cases.py`): MIT, see `LICENSE`.
- Documentation, tables in `expected/`, `claims_register.md`, `prereg_scorecard.md`, `FREEZE.md`, `CASE_STUDIES.md`: CC BY 4.0.
- `responses/` (outputs of Meta AI Muse Spark 1.3 and gemini-3.5-flash): see the respective providers' terms of use.
- HypoBench (`ChicagoHAI/HypoGeniC-datasets`, pinned commit `7e4bbc341ee90b7efaa607f67a81543cd68cdf2e`): full dataset splits are NOT included and are downloaded by `reproduce.sh`. However, the 24 data-arm prompts in `llm_pack/prompts.jsonl` and `llm_pack/prompts_txt/` (`C_data` and `D_lit_data`) include 40 truncated (280-character) training examples per prompt from those datasets under the upstream MIT License reproduced below.

## Upstream Dataset Licence (`ChicagoHAI/HypoGeniC-datasets`)

```text
MIT License

Copyright (c) 2024 Chicago Human+AI Lab

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
