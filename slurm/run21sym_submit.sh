#!/bin/bash
# Run 21: run 20 (Malata) with the Step-0 corpus redrawn by Jay's symbolic model (symbolic/corpus.py) at the same
# 464,024 primaries, then the paper-2 headline Adam Trig. 5 deg P optimizations (kernel, grid and centre) on it with
# the paper's settings (rerun_mean5k_submit.sh, r20 block). Run folder 21_malata_symbolic: inputs, the run-20 DeepSets
# recon and ugrid.pt are links to run 20; corpus and kernel widths are its own. Guard: slurm/run21sym_guard.sh.
#   bash slurm/run21sym_submit.sh [corpus|bw|opt|all] [dependency job id]
#   corpus  primaries (test) -> draw, NTASKS array tasks on serial_requeue (8 CPUs, 55 GB, 1 h) -> merge (test)
#   bw      shower-frame kernel widths, one GPU job per species (gpu_requeue)
#   opt     Adam Trig. 5 deg P from grid and centre, each a chain of 3 x 10 h gpu_requeue jobs
# Each stage waits for the previous one (afterok) when run with 'all', or for the given job id.
set -e
W=/n/home05/zdimitrov/tambo/TambOpt_symscore
cd $W
WHAT=${1:-all}; DEP=${2:-}; NTASKS=${NTASKS:-400}; STEPS=${STEPS:-2000}; NCONT=${NCONT:-2}
V=/n/holylfs05/LABS/arguelles_delgado_lab/Everyone/zdimitrov/detector_optimization_v6
R20=$V/20_malata_showerframe/v6_run_00/cashed_showers_tau_dual.pt
N=$V/21_malata_symbolic; DST=$N/v6_run_00; LOG=$N/slurm_logs
dep () { [ -n "$1" ] && echo "--dependency=afterok:$1"; }
CORPUS="source slurm/env.sh; export PYTHONDONTWRITEBYTECODE=1; python -u symbolic/corpus.py"
ARGS="--src $R20 --dst $DST --name cashed_showers_tau_dual"

if [ $WHAT = all ] || [ $WHAT = corpus ]; then
    j1=$(sbatch --parsable $(dep $DEP) --chdir=$W -p test -c 2 --mem=32g -t 01:00:00 -J r21_prim -o $LOG/prim_%j.out \
         --wrap "$CORPUS primaries $ARGS")
    j2=$(sbatch --parsable --dependency=afterok:$j1 --chdir=$W -p serial_requeue --requeue -c 8 --mem=55g -t 01:00:00 \
         --array=0-$((NTASKS - 1)) -J r21_draw -o $LOG/draw_%A_%a.out --wrap "$CORPUS draw $ARGS --tasks $NTASKS")
    DEP=$(sbatch --parsable --dependency=afterok:$j2 --chdir=$W -p test -c 4 --mem=64g -t 08:00:00 -J r21_merge \
          -o $LOG/merge_%j.out --wrap "$CORPUS merge $ARGS && cp $R20.filter.json $DST/cashed_showers_tau_dual.pt.filter.json")
    echo "corpus: primaries $j1, draw $j2 ($NTASKS tasks), merge $DEP"
fi
if [ $WHAT = all ] || [ $WHAT = bw ]; then
    DEP=$(RUN_GUARD=run21sym sbatch --parsable $(dep $DEP) --chdir=$W --mail-type=NONE -J kernel_bw_run21sym \
          -o $LOG/bw_%A_%a.out slurm/kernel_bw_run19.sh)
    echo "bw: $DEP"
fi
if [ $WHAT = all ] || [ $WHAT = opt ]; then
    PLAT="--plateau-every 25 --plateau-patience 4 --plateau-factor 0.5 --plateau-tol 0.05 --plateau-min-frac 0.0333333 --n-score 10240"
    COMMON="TAMBOPT_TIME_MODEL=mean TAMBOPT_TIME_NOISE=0 BATCH=5120 ACCUM=1 CHUNK=0 SCORE_CHUNK=0 CKPT_EVERY=25 CHAIN=1"
    for s in grid center; do
        e="RUN_GUARD=run21sym TRIG_AREA=2 TRIG_MODE=poisson SUFFIX_OVERRIDE=swgotrig_l0p3_k3_a2_lr10_${s}_b2048_m5k"
        SB="sbatch --parsable --chdir=$W -p gpu_requeue -t 10:00:00 --exclude=holygpu8a19102 --mail-type=NONE -J r21_trig5_$s -o $LOG/opt_%j-%x.out"
        j=$(env $COMMON $e XARGS="$PLAT" $SB $(dep $DEP) slurm/kernel_opt_run19.sh $s swgotrig 0.3 10 $STEPS)
        for c in $(seq $NCONT); do
            j=$(env $COMMON $e XARGS="$PLAT" PREV_JOB=$j $SB -d afternotok:$j slurm/kernel_opt_run19.sh $s swgotrig 0.3 10 $STEPS)
        done
        echo "opt $s: last job $j"
    done
fi
