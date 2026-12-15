#!/usr/bin/env bash
# One-command reproduction of every result in the paper.
#   bash reproduce.sh            # all steps (about 15 minutes on one CPU)
#   bash reproduce.sh <step>     # data | tests | prompts | sims | extension | layer1 | layer2 | mech | extras | check
# Requires: Python 3.12 with requirements.txt, git, network access to github.com for the pinned HypoBench data.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python3}
WORK=work
DATASETS_SHA=7e4bbc341ee90b7efaa607f67a81543cd68cdf2e
G=(git -c "safe.directory=*")   # avoids "dubious ownership" errors on shared or mounted folders
step_data() {
  if [ ! -d "$WORK/data/.git" ]; then mkdir -p "$WORK/data"; "${G[@]}" -C "$WORK/data" init -q; "${G[@]}" -C "$WORK/data" remote add origin https://github.com/ChicagoHAI/HypoGeniC-datasets.git; fi
  "${G[@]}" -C "$WORK/data" fetch -q --depth 1 origin "$DATASETS_SHA"; "${G[@]}" -C "$WORK/data" checkout -q FETCH_HEAD
  [ "$("${G[@]}" -C "$WORK/data" rev-parse HEAD)" = "$DATASETS_SHA" ] && echo "datasets pinned at $DATASETS_SHA"
}
step_tests()   { $PY -m pytest -q tests; }
step_prompts() { mkdir -p "$WORK/prompts"; (cd "$WORK/prompts" && $PY ../../llm_pack/make_llm_pack.py >/dev/null)
                 a=$(sha256sum "$WORK/prompts/prompts.jsonl" | cut -c1-16); b=$(sha256sum llm_pack/prompts.jsonl | cut -c1-16)
                 [ "$a" = "$b" ] && echo "prompts regenerate identically ($a)" || { echo "PROMPTS DIFFER $a vs $b"; return 1; }; }
step_sims()    { $PY sims/claim_sim.py --exp check A B C D E F G H I --reps 20000 --rep-real 600 --out "$WORK/sims"; }
step_extension() { $PY sims/extension_screen.py --reps 40000 --out "$WORK/sims/tables/E_two_stage.csv" >/dev/null; }
step_layer1()  { $PY sims/layer1_admission.py --data "$WORK/data" --out "$WORK/layer1" --reps 300; }
step_layer2()  {
  for pair in muse:muse_spark_1_3.jsonl gemini:gemini_3_5_flash.jsonl; do
    m=${pair%%:*}; f=${pair##*:}
    $PY sims/layer2_audit.py score   --resp "responses/$f" --cache "$WORK/cache_$m" --data "$WORK/data/real"
    mkdir -p "$WORK/layer2_$m"
    $PY sims/layer2_audit.py analyze --resp "responses/$f" --cache "$WORK/cache_$m" --data "$WORK/data/real" --out "$WORK/layer2_$m"
  done
  mkdir -p "$WORK/layer2_muse_notic"
  $PY sims/layer2_audit.py analyze --resp responses/muse_spark_1_3.jsonl --cache "$WORK/cache_muse" --data "$WORK/data/real" --no-tic --out "$WORK/layer2_muse_notic"
}
step_mech()    { $PY sims/mechanisms.py; }
step_extras()  { $PY sims/audit_extras.py; }
step_check()   { $PY sims/check_outputs.py --work "$WORK" --expected expected; }
case "${1:-all}" in
  all) step_data; step_tests; step_prompts; step_sims; step_extension; step_layer1; step_layer2; step_mech; step_extras; step_check ;;
  data|tests|prompts|sims|extension|layer1|layer2|mech|extras|check) "step_$1" ;;
  *) echo "unknown step: $1"; exit 2 ;;
esac
