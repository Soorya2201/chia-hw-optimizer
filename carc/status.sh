#!/usr/bin/env bash
# What is queued, what has finished, and the latest numbers. From the repo root:
#     bash carc/status.sh
cd "$(dirname "$0")/.."
echo "== jobs"
squeue -u "$USER" -o "%.18i %.14j %.8T %.10M %.20R" 2>/dev/null || echo "(squeue not available)"
echo
echo "== finished runs per part (seeds per method)"
for f in $(find results_carc -name curves.json 2>/dev/null | sort); do
    .venv/bin/python - "$f" <<'PY'
import json, sys
c = json.load(open(sys.argv[1]))
print(sys.argv[1], {w: {m: len(s) for m, s in ms.items()} for w, ms in c.items()})
PY
done
echo
echo "== errors in logs"
grep -l -E "ERROR|Traceback|CUDA out of memory|CANCELLED" logs/*.out 2>/dev/null || echo "none"
echo
echo "== hypothesis cells finished: $(ls results_carc/hyp 2>/dev/null | wc -l | tr -d ' ') of $(.venv/bin/python -m experiments.hypotheses count --kind cpu 2>/dev/null) cpu + $(.venv/bin/python -m experiments.hypotheses count --kind gpu 2>/dev/null) gpu + $(.venv/bin/python -m experiments.hypotheses count --kind gpu_big 2>/dev/null) big (started or done)"
[ -f results_carc/hypotheses.md ] && grep -E "^### |^\*\*" results_carc/hypotheses.md
[ -f results_carc/results.md ] && cat results_carc/results.md
[ -f results_carc/gem5_validation.csv ] && grep -h "Spearman" logs/chia-gem5-validate-*.out 2>/dev/null
true
