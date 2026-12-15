#!/usr/bin/env bash
# The whole Week 1 ladder in one go: R0..R6 rows, a drift check, two traces, one tarball to copy off.
# Day 5 dress rehearsal on the T4, Day 6 for real on the A100. Run from mlsys-month/.
#
#   T4:    B=4  T=1024 STEPS=20 TAG="T4 day5 rehearsal" PREFIX=t4   bash 01_perf/run_ladder.sh
#   A100:  B=16 T=1024 STEPS=50 TAG="A100 day6"         PREFIX=a100 bash 01_perf/run_ladder.sh
#
# A rung that crashes (e.g. OOM) is logged as FAILED and the script carries on, so paid time is never
# wasted on one bad rung. Every run's full output goes to 01_perf/traces/logs_<PREFIX>/ (gitignored).
# Takes ~15 min on a T4 (each compiled rung spends ~1 min compiling).
set -uo pipefail

B=${B:-4}; T=${T:-1024}; STEPS=${STEPS:-20}; WARMUP=${WARMUP:-10}
TAG=${TAG:-"ladder"}; PREFIX=${PREFIX:-run}
CSV=${CSV:-01_perf/results/ladder.csv}
RUNGS=${RUNGS:-"0 1 2 3 4 5 6"}
EXTRA=${EXTRA:-}   # extra bench.py flags for every run, e.g. EXTRA="--device cpu --amp none --n_layer 2" for a smoke test
TRACE_DIR=01_perf/traces; LOG_DIR=$TRACE_DIR/logs_$PREFIX
mkdir -p "$TRACE_DIR" "$LOG_DIR" "$(dirname "$CSV")"

[ -f mlsys/gpt.py ] || { echo "run me from mlsys-month/"; exit 1; }
echo "== ladder: B=$B T=$T steps=$STEPS warmup=$WARMUP tag='$TAG' -> $CSV"
python -c "import torch; print('torch', torch.__version__, '|', torch.cuda.get_device_name() if torch.cuda.is_available() else 'no CUDA')"
git log --oneline -1 2>/dev/null

FAILED=()
run() {   # run <name> <bench.py args...>: one bench.py call, output to a log, one summary line on screen
    local name=$1; shift
    local log="$LOG_DIR/$name.log"
    local t0=$SECONDS
    # shellcheck disable=SC2086
    if python 01_perf/bench.py "$@" $EXTRA > "$log" 2>&1; then
        local row; row=$(grep "rung=" "$log" | tail -1)
        printf "  %-12s OK   %4ds | %s\n" "$name" $((SECONDS - t0)) \
            "$(echo "$row" | grep -oE 'ms_step=[^ ]+|tok_s=[^ ]+|peak_mem_gb=[^ ]+|mfu=[^ ]+' | tr '\n' ' ')"
    else
        printf "  %-12s FAILED (%ds): last lines of %s:\n" "$name" $((SECONDS - t0)) "$log"
        tail -3 "$log" | sed 's/^/      /'
        FAILED+=("$name")
    fi
}

echo "== 1. ladder rows"
for r in $RUNGS; do
    run "R$r" --rung "$r" --B "$B" --T "$T" --warmup "$WARMUP" --steps "$STEPS" --tag "$TAG" --csv "$CSV"
done

echo "== 2. drift check (R5 again, right after R6: R5 vs R6 is the fused-AdamW comparison)"
run "R5_again" --rung 5 --B "$B" --T "$T" --warmup "$WARMUP" --steps "$STEPS" --tag "$TAG R5 again (drift check)" --csv "$CSV"

echo "== 3. traces (profiled runs are slower, so their rows go to a throwaway CSV)"
run "trace_R2" --rung 2 --B "$B" --T "$T" --warmup 5 --steps 6 --trace "$TRACE_DIR/${PREFIX}_r2_eager.json" --csv /tmp/trace.csv
run "trace_R3" --rung 3 --B "$B" --T "$T" --warmup 5 --steps 6 --trace "$TRACE_DIR/${PREFIX}_r3_compiled.json" --csv /tmp/trace.csv

echo "== 4. bundle to copy off the machine"
OUT=${OUT:-/tmp/${PREFIX}_ladder.tgz}   # on a pod, OUT=/workspace/a100_ladder.tgz makes it visible in the Jupyter file browser
tar czf "$OUT" "$CSV" "$TRACE_DIR/${PREFIX}_r2_eager.json" "$TRACE_DIR/${PREFIX}_r3_compiled.json" "$LOG_DIR" 2>/dev/null
ls -lh "$OUT"

if [ ${#FAILED[@]} -eq 0 ]; then
    echo "== done: every run OK. Copy $OUT off the machine BEFORE you terminate it."
else
    echo "== done with FAILURES: ${FAILED[*]} (see $LOG_DIR). Copy $OUT off the machine anyway."
    exit 1
fi
