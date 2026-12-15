#!/bin/bash
# One HTCondor job: run_pf.sh -S chain,cache ([T] inference -> Genfit -> track tables -> [HitPF] shards) on one list of
# EDM4hep reconstruction files, inside the Key4hep nightly (torch, uproot, pyarrow, k4run), in the job's scratch;
# the shards, track tables and step-A labels are copied to OUTROOT/<sample>/{cache,tracks,labels}.
#   job.sh <list> <sample>          (environment: see run.sub)
set -u
LIST=$1; S=$2
: "${REPO:?}" "${T_CKPT:?}" "${OUTROOT:?}"
NIGHTLY=${NIGHTLY:-2026-10-04}; T_NAME=${T_NAME:-t}
OUT=$OUTROOT/$S
set --                                                         # key4hep setup.sh parses "$@"
source /cvmfs/sw-nightlies.hsf.org/key4hep/setup.sh --spack -r "$NIGHTLY" >/dev/null 2>&1
export TORCH_PY=python OMP_NUM_THREADS=1 MPLCONFIGDIR=$PWD/mpl CUDA_VISIBLE_DEVICES=
W=${_CONDOR_SCRATCH_DIR:-$PWD}/w
echo "$(date) $(hostname) $S $(basename "$LIST") $(wc -l < "$LIST") files nproc=$(nproc)"
bash "$REPO/pipeline/pretrain/mlpf/run_pf.sh" -s "$LIST" -w "$W" -m "$T_NAME=$T_CKPT" \
    -a 1 -t "${THREADS:-4}" -j "${THREADS:-4}" -b 1000 -S chain,cache
rc=$?
n=$(ls "$W/cache" 2>/dev/null | grep -c '\.ptz$')
echo "$(date) run_pf rc=$rc, $n shards"
mkdir -p "$OUT/cache" "$OUT/tracks" "$OUT/labels"
cp "$W"/cache/*.ptz "$W"/cache/*.json "$OUT/cache/" && cp "$W/chain/tracks_$T_NAME"/*.parquet "$OUT/tracks/" \
  && cp "$W/chain/labels_$T_NAME"/*.npz "$OUT/labels/" || { echo "copy to $OUT failed"; exit 3; }
[ "$n" -eq "$(wc -l < "$LIST")" ] || { echo "only $n of $(wc -l < "$LIST") shards"; exit 2; }
echo "$(date) done"
