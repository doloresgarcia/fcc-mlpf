#!/bin/bash
# From a [HitPF] checkpoint to particles and the event metric, for the held-out events of one sample:
#   predict.py (labels) -> bad_tracks.py (E/p check) -> export_clusters.py -> energy_correction.py -> event_energy.py
# Every step skips its output if it exists. The energy correction is mlpf code: EC_PYTHON is the command that runs
# python in an environment with MLPF_REPO's dependencies (dgl, gatr), e.g.
#   EC_PYTHON="singularity exec --nv -B /eos -B /afs gatr_v9.sif env PYTHONPATH=$MLPF_REPO python"
#
#   run_particles.sh -c runs/pf/ep_009.pt -s sources.txt -k work/cache -t work/tracks -e ec.ckpt \
#       -n zuds91 -E 91.2 -o out/ep009 [-g 2] [-x]
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
GPUS=1; CHAIN=""; MODEL=""; TRACKS=""; RAW=0
usage() { sed -n '2,10p' "$0"; exit 1; }
while getopts "c:s:k:t:w:m:e:n:E:o:g:xh" o; do
  case $o in
    c) CKPT=$OPTARG ;; s) SOURCES=$OPTARG ;; k) CACHE=$OPTARG ;; t) TRACKS=$OPTARG ;;
    w) CHAIN=$OPTARG ;; m) MODEL=$OPTARG ;; e) EC_CKPT=$OPTARG ;; n) NAME=$OPTARG ;; E) SQRTS=$OPTARG ;;
    o) OUT=$OPTARG ;; g) GPUS=$OPTARG ;; x) RAW=1 ;; *) usage ;;
  esac
done
: "${CKPT:?-c}" "${SOURCES:?-s}" "${CACHE:?-k}" "${EC_CKPT:?-e}" "${NAME:?-n}" "${SQRTS:?-E}" "${OUT:?-o}"
: "${MLPF_REPO:?set MLPF_REPO to an mlpf checkout (energy-correction heads)}"
PY=${TORCH_PY:-python}; ECPY=${EC_PYTHON:-python}
if [ -n "$TRACKS" ]; then TRK=(--tracks-dir "$TRACKS"); else TRK=(--chain-work "${CHAIN:?-t or -w and -m}" --model "${MODEL:?-m}"); fi
mkdir -p "$OUT"; OUT=$(cd "$OUT" && pwd); P=$OUT/$NAME
log() { echo "$(date '+%F %T') [$NAME] $*"; }

[ -f "${P}_labels.npz" ] || { log "predict"; $PY "$HERE/predict.py" --ckpt "$CKPT" --sources "$SOURCES" --shard-cache "$CACHE" --out "$P"; }
LAB=${P}_ep_labels.npz
if [ "$RAW" = 1 ]; then LAB=${P}_labels.npz
else [ -f "$LAB" ] || { log "E/p check"; $PY "$HERE/bad_tracks.py" --labels "${P}_labels.npz" --out "$LAB" --sources "$SOURCES" --shard-cache "$CACHE"; }
fi
log "export clusters"; $PY "$HERE/export_clusters.py" --labels "$LAB" --sources "$SOURCES" --shard-cache "$CACHE" --outdir "${P}_clusters" "${TRK[@]}"
log "energy correction ($GPUS shard(s))"
# one shard per GPU, taken from the GPUs this job was given (CUDA_VISIBLE_DEVICES, e.g. set by a scheduler)
IFS=, read -r -a VISIBLE <<< "${CUDA_VISIBLE_DEVICES:-$(seq -s, 0 $((GPUS - 1)))}"
for ((i = 0; i < GPUS; i++)); do
  CUDA_VISIBLE_DEVICES=${VISIBLE[$((i % ${#VISIBLE[@]}))]} MLPF_REPO=$MLPF_REPO $ECPY "$HERE/energy_correction.py" "${P}_clusters" "${P}_ec" \
    --ckpt "$EC_CKPT" --shard "$i/$GPUS" > "${P}_ec_$i.log" 2>&1 &
done
wait
grep -h "EC ckpt" "${P}"_ec_*.log | head -1
log "event metric"; $PY "$HERE/event_energy.py" sample --clusters "${P}_clusters" --ec "${P}_ec" --name "$NAME" --sqrt-s "$SQRTS" \
  --out "${P}_event_energy.npz" --plot "${P}_event_energy"
