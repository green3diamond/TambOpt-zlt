#!/bin/bash
# Run 22: layout optimization on the symbolic corpus of run 21 (guard slurm/run21sym_guard.sh) with reconstruction B
# (recon_variants.py seed_hits, scripts/paper2/variant_recon.py), the nearest-point kernel with a 5 m soft edge, the
# utility (>= 3 detectors with >= 1 expected particle, smooth step) x reward centred on 0.25 deg, and per-shower
# gradient clipping at the 75th percentile of the active showers (docs/10_recon-decision-run22.md).
#   bash slurm/run22_submit.sh [opt|smoke|btest|bsmoke] [steps]
#   STARTS="best grid center ugrid" bash slurm/run22_submit.sh btest 200   continues the btest runs to 200 steps (same
#   output folders, resumed from opt_state.pt); ugrid = the uniform grid of paper 1 (119 m spacing), a new run      opt: grid and centre, chains of 1 + NCONT gpu_requeue jobs
set -e
W=/n/home05/zdimitrov/tambo/TambOpt
cd $W
WHAT=${1:-opt}; STEPS=${2:-400}; NCONT=${NCONT:-2}
T=/n/holylfs05/LABS/arguelles_delgado_lab/Everyone/zdimitrov/tmp_rings
LOG=/n/holylfs05/LABS/arguelles_delgado_lab/Everyone/zdimitrov/detector_optimization_v6/21_malata_symbolic/slurm_logs
RECON="--recon-type variant --recon-folder $T/symscore/sig/RV/t5_hits_counts --variant-start $T/c8ft/ft20_nearest --clip-shower-pct 75"
KERNEL="TAMBOPT_KERNEL_NEAREST=1 TAMBOPT_KERNEL_NEAREST_W1=1 TAMBOPT_KERNEL_NEAREST_SOFT=5 TAMBOPT_TIME_MODEL=mean TAMBOPT_TIME_NOISE=0"
UTIL="RUN_GUARD=run21sym TRIG_AREA=2 TRIG_MODE=step TRIG_MU0=1 TRIG_SLOPE=10 TAMBOPT_TRIG_KSTEP=2.5 TRIG_THETA=0.25 TRIG_WIDTH=0.1 TRIG_QREF=5"
if [ $WHAT = smoke ]; then
    env $KERNEL $UTIL BATCH=256 ACCUM=1 CHUNK=8 SCORE_CHUNK=8 CKPT_EVERY=1 SUFFIX_OVERRIDE=run22_smoke XARGS="$RECON --n-score 256 --score-every 1 --log-every 1" \
        sbatch --parsable --chdir=$W -p gpu_test -t 00:30:00 --mem=64g --constraint="" --no-requeue --mail-type=NONE -J r22_smoke \
        -o $T/run22/smoke_%j.out slurm/kernel_opt_run19.sh grid swgotrig 0 10 2
    exit 0
fi
# btest / bsmoke (docs/11_drift-limiter-plan.md): + the hit-boundary gradient term (window BND m) and revert-to-best;
# btest: 100-step runs from the step-50 cluster of run 22, the grid and the centre, scored every 10 steps
BND=${BND:-20}
LIMIT="--hit-boundary $BND --plateau-revert --revert-tol 0.1"
if [ $WHAT = bsmoke ]; then
    env $KERNEL $UTIL BATCH=256 ACCUM=1 CHUNK=8 SCORE_CHUNK=64 CKPT_EVERY=1 SUFFIX_OVERRIDE=run22b_smoke XARGS="$RECON $LIMIT --n-score 256 --plateau-every 1 --plateau-tol 0.05 --log-every 1" \
        sbatch --parsable --chdir=$W -p gpu_test -t 00:30:00 --mem=64g --constraint="" --no-requeue --mail-type=NONE -J r22b_smoke \
        -o $T/run22/bsmoke_%j.out slurm/kernel_opt_run19.sh grid swgotrig 0 200 3
    exit 0
fi
if [ $WHAT = btest ]; then
    STEPS=${2:-100}
    PLAT="--plateau-every 10 --plateau-patience 4 --plateau-factor 0.5 --plateau-tol 0.05 --plateau-min-frac 0.0333333 --n-score 10240"
    COMMON="BATCH=5120 ACCUM=1 CHUNK=0 SCORE_CHUNK=0 CKPT_EVERY=10 CHAIN=1"
    LAST=""
    for s in ${STARTS:-best grid center}; do
        init=$s; [ $s = best ] && init=$T/run22/center_best50.pt
        [ $s = ugrid ] && init=/n/holylfs05/LABS/arguelles_delgado_lab/Everyone/zdimitrov/detector_optimization_v6/21_malata_symbolic/diagnostics/paper1/ugrid.pt
        e="SUFFIX_OVERRIDE=run22b_bnd${BND}_revert_clip75_lr10_${s}_b5120"
        SB="sbatch --parsable --chdir=$W -p gpu_requeue -t 08:00:00 --mail-type=NONE -J r22b_$s -o $LOG/opt_%j-%x.out"
        j=$(env $KERNEL $UTIL $COMMON $e XARGS="$RECON $LIMIT $PLAT" $SB slurm/kernel_opt_run19.sh $init swgotrig 0 10 $STEPS)
        echo "btest $s: first job $j"
        for c in $(seq $NCONT); do
            j=$(env $KERNEL $UTIL $COMMON $e XARGS="$RECON $LIMIT $PLAT" PREV_JOB=$j $SB -d afternotok:$j slurm/kernel_opt_run19.sh $init swgotrig 0 10 $STEPS)
        done
        echo "btest $s: last job $j"; LAST="$LAST:$j"
    done
    sbatch --parsable -p serial_requeue -t 00:01:00 --mem=100m -J run22b_${STEPS}_ended --mail-type=END -d afterany$LAST --wrap="echo done" -o /dev/null
    exit 0
fi
# bc8 [steps] (after btest 200): Adam with the limiter on CORSIKA 8 training showers (--pool c8: Hamza's combined_<species>.h5,
# read in place, disjoint from the *_test.h5 scoring showers), starting from each btest run's LAST step-200 layout
# (tmp_rings/run22/last200_<start>.pt), fresh optimizer, NEW output folders <btest suffix>_c8ft; scoring set = the
# last N_SCORE (default 4096) showers of the CORSIKA pool. C8N = showers held in memory (default 20000).
# bc8smoke: the same on gpu_test, 1,000 showers, 2 steps.
if [ $WHAT = bc8 ] || [ $WHAT = bc8smoke ]; then
    STEPS=${2:-100}; C8N=${C8N:-20000}; NS=${N_SCORE:-4096}
    PLAT="--plateau-every 10 --plateau-patience 4 --plateau-factor 0.5 --plateau-tol 0.05 --plateau-min-frac 0.0333333"
    COMMON="BATCH=5120 ACCUM=1 CHUNK=0 SCORE_CHUNK=0 CKPT_EVERY=10 CHAIN=1"
    LAST=""
    for s in ${STARTS:-best grid center ugrid}; do
        init=$T/run22/last200_$s.pt; suf=run22b_bnd${BND}_revert_clip75_lr10_${s}_b5120_c8ft
        if [ $WHAT = bc8smoke ]; then
            env $KERNEL $UTIL BATCH=256 ACCUM=1 CHUNK=8 SCORE_CHUNK=64 CKPT_EVERY=1 SUFFIX_OVERRIDE=${suf}_smoke \
                XARGS="$RECON $LIMIT $PLAT --pool c8 --c8-showers 1000 --n-score 256 --log-every 1" \
                sbatch --parsable --chdir=$W -p gpu_test -t 00:45:00 --mem=64g --constraint="" --no-requeue --mail-type=NONE \
                -J r22c8_smoke -o $T/run22/bc8smoke_%j.out slurm/kernel_opt_run19.sh $init swgotrig 0 10 2
            exit 0
        fi
        SB="sbatch --parsable --chdir=$W -p gpu_requeue -t 08:00:00 --mail-type=NONE -J r22c8_$s -o $LOG/opt_%j-%x.out"
        X="$RECON $LIMIT $PLAT --pool c8 --c8-showers $C8N --n-score $NS"
        j=$(env $KERNEL $UTIL $COMMON SUFFIX_OVERRIDE=$suf XARGS="$X" $SB slurm/kernel_opt_run19.sh $init swgotrig 0 10 $STEPS)
        echo "bc8 $s: first job $j"
        for c in $(seq $NCONT); do
            j=$(env $KERNEL $UTIL $COMMON SUFFIX_OVERRIDE=$suf XARGS="$X" PREV_JOB=$j $SB -d afternotok:$j slurm/kernel_opt_run19.sh $init swgotrig 0 10 $STEPS)
        done
        echo "bc8 $s: last job $j"; LAST="$LAST:$j"
    done
    sbatch --parsable -p serial_requeue -t 00:01:00 --mem=100m -J run22b_c8ft_ended --mail-type=END -d afterany$LAST --wrap="echo done" -o /dev/null
    exit 0
fi
# blbfgs (after btest 200): chunked L-BFGS polish (scripts/04_optimize_lbfgs_kernel.py run_lbfgs) from the best layout of
# each btest run, in a NEW output folder (<btest suffix>_lbfgs, seeded with a copy of the btest run's opt_state.pt, so
# the Adam stage is skipped and the btest folders stay untouched). LBFGS_CHUNKS chunks of 4,096 showers (default 10),
# up to 40 closures each; the closure is the plain backpropagated utility (no clipping, no hit-boundary term).
if [ $WHAT = blbfgs ]; then
    STEPS=${2:-200}; NCH=${LBFGS_CHUNKS:-10}
    PLAT="--plateau-every 10 --plateau-patience 4 --plateau-factor 0.5 --plateau-tol 0.05 --plateau-min-frac 0.0333333 --n-score 10240"
    COMMON="BATCH=5120 ACCUM=1 CHUNK=0 SCORE_CHUNK=0 CKPT_EVERY=10 CHAIN=1 LBFGS_CHUNKS=$NCH LBFGS_EVENTS=4096 LBFGS_MAXITER=40"
    D=/n/holylfs05/LABS/arguelles_delgado_lab/Everyone/zdimitrov/detector_optimization_v6/21_malata_symbolic
    LAST=""
    for s in ${STARTS:-best grid center ugrid}; do
        init=$s; [ $s = best ] && init=$T/run22/center_best50.pt
        [ $s = ugrid ] && init=$D/diagnostics/paper1/ugrid.pt
        src=$D/test_v6_run_04_optimize_lbfgs_kernel_run22b_bnd${BND}_revert_clip75_lr10_${s}_b5120
        suf=run22b_bnd${BND}_revert_clip75_lr10_${s}_b5120_lbfgs
        dst=$D/test_v6_run_04_optimize_lbfgs_kernel_$suf
        mkdir -p $dst; [ -f $dst/opt_state.pt ] || cp $src/opt_state.pt $dst/opt_state.pt
        SB="sbatch --parsable --chdir=$W -p gpu_requeue -t 08:00:00 --mail-type=NONE -J r22l_$s -o $LOG/opt_%j-%x.out"
        j=$(env $KERNEL $UTIL $COMMON SUFFIX_OVERRIDE=$suf XARGS="$RECON $LIMIT $PLAT" $SB slurm/kernel_opt_run19.sh $init swgotrig 0 10 $STEPS)
        echo "blbfgs $s: first job $j"
        for c in $(seq $NCONT); do
            j=$(env $KERNEL $UTIL $COMMON SUFFIX_OVERRIDE=$suf XARGS="$RECON $LIMIT $PLAT" PREV_JOB=$j $SB -d afternotok:$j slurm/kernel_opt_run19.sh $init swgotrig 0 10 $STEPS)
        done
        echo "blbfgs $s: last job $j"; LAST="$LAST:$j"
    done
    sbatch --parsable -p serial_requeue -t 00:01:00 --mem=100m -J run22b_lbfgs_ended --mail-type=END -d afterany$LAST --wrap="echo done" -o /dev/null
    exit 0
fi
PLAT="--plateau-every 25 --plateau-patience 4 --plateau-factor 0.5 --plateau-tol 0.05 --plateau-min-frac 0.0333333 --n-score 10240"
COMMON="BATCH=5120 ACCUM=1 CHUNK=0 SCORE_CHUNK=0 CKPT_EVERY=10 CHAIN=1"
for s in grid center; do
    e="SUFFIX_OVERRIDE=run22_reconB_hit3_th0p25_nearsoft5_clip75_lr10_${s}_b5120"
    SB="sbatch --parsable --chdir=$W -p gpu_requeue -t 10:00:00 --mail-type=NONE -J r22_$s -o $LOG/opt_%j-%x.out"
    j=$(env $KERNEL $UTIL $COMMON $e XARGS="$RECON $PLAT" $SB slurm/kernel_opt_run19.sh $s swgotrig 0 10 $STEPS)
    echo "opt $s: first job $j"
    for c in $(seq $NCONT); do
        j=$(env $KERNEL $UTIL $COMMON $e XARGS="$RECON $PLAT" PREV_JOB=$j $SB -d afternotok:$j slurm/kernel_opt_run19.sh $s swgotrig 0 10 $STEPS)
    done
    echo "opt $s: last job $j"
done
