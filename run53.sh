#!/bin/bash
# Round 53 launcher for a DSMLP GPU pod.  Usage (from anywhere):
#   bash run53.sh            # full run: smoke -> select -> test -> (gated) confirm, then the CPU report
#   SMOKE=1 bash run53.sh    # smoke checks only (about 5 GPU-minutes); read outputs/steer53/smoke.json
#   MODE=select bash run53.sh  /  FORCE_CONFIRM=1 bash run53.sh   (see README, "Running")
#   SELF=1 bash run53.sh     # self-contained: rebuilds all inputs, needs no previous outputs (README, "Self-contained mode")
# Env: CAPSTONE (default $HOME/DSC180-Capstone, the q2-steer50 checkout), LAYER (enc)
set -o pipefail
stamp() { echo "== [$(date '+%F %T')] $*"; }
REPO=$(cd "$(dirname "$0")" && pwd)
export CAPSTONE=${CAPSTONE:-$HOME/DSC180-Capstone}
export P48_OUT=$CAPSTONE/outputs/pareto48L
export HF_HOME=${HF_HOME:-$HOME/hf-cache} HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
export USE_TF=0 USE_TORCH=1 TRANSFORMERS_NO_TF=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
[ "$SMOKE" = 1 ] && export MODE=smoke
# SELF=1: self-contained mode (no previous outputs needed; downloads models and the CamEdit shard, so stay online)
if [ "$SELF" = 1 ]; then
  export HF_HUB_OFFLINE=${HF_HUB_OFFLINE_SELF:-0}
  [ "$SMOKE" = 1 ] && export MODE=data,direction,scenes,thresholds,smoke
  OUTDIR=$CAPSTONE/outputs/steer53_self
else
  OUTDIR=$CAPSTONE/outputs/steer53
fi

stamp "round 53 | repo $REPO | capstone $CAPSTONE | self-contained ${SELF:-0} | mode ${MODE:-all}"
nvidia-smi -L || { stamp "no GPU visible: run this inside a GPU pod"; exit 1; }

# ---- prerequisites (README, "Before you run")
branch=$(git -C "$CAPSTONE" rev-parse --abbrev-ref HEAD 2>/dev/null)
[ "$branch" = "q2-steer50" ] || stamp "WARNING: $CAPSTONE is on branch '$branch', expected q2-steer50"
missing=0
[ "$SELF" = 1 ] || for f in outputs/pareto48L outputs/steer50/enc_direction.pt outputs/steer51/d/manifest.json \
         outputs/steer51/d/select/manifest.json outputs/steer51/d/test/manifest.json \
         outputs/steer51/d/pres/pres.json; do
  [ -e "$CAPSTONE/$f" ] || { stamp "MISSING: $CAPSTONE/$f"; missing=1; }
done
[ "$SELF" = 1 ] || [ -d "$CAPSTONE/outputs/steer51/d/target_tfg/test" ] || stamp "note: F2 outputs missing; the explicit_f2 arm is skipped"
[ "$missing" = 0 ] || { stamp "copy the missing outputs first, or run self-contained: SELF=1 bash run53.sh"; exit 1; }
[ -d "$CAPSTONE/downloads/narfm/na-rfm" ] || (cd "$CAPSTONE" && bash scripts/setup_narfm.sh) || exit 1
python -m pip install --user -q -r "$CAPSTONE/steering/sd_dof/requirements.txt" pyarrow || { stamp "pip FAILED"; exit 1; }

# ---- GPU stages, then the CPU report
cd "$CAPSTONE"
python "$REPO/narfm53/steer53.py"
rc=$?
python "$REPO/narfm53/report53.py" "$OUTDIR" && stamp "report (so far): $OUTDIR/report/report.md"
case $rc in
  0) echo "##### ALL DONE" ;;
  3) stamp "STOPPED EARLY: a stage reached its GPU-hour cap. Relaunch the same command to continue."; exit 3 ;;
  4) stamp "STOPPED: the retrained direction failed the recognition gate (data/direction/direction.json)"; exit 4 ;;
  *) stamp "DRIVER FAILED (exit $rc); rerunning resumes. Send the traceback above."; exit 1 ;;
esac
