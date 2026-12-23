#!/bin/bash
# Landscape tests of the run 22 layouts (scripts/paper3/landscape.py). Run 22 settings as tmp_rings/run22/angles.sh.
#   bash scripts/paper3/landscape.sh smoke        gpu_test: positions, first 5 blocks of both tables, gate
#   bash scripts/paper3/landscape.sh full         gpu_requeue: tables (4 + 2 parts), then the tests per start, then a mail
#   (inside a job) bash scripts/paper3/landscape.sh run <arguments of landscape.py>[ , <next command> ...]
#   bash scripts/paper3/landscape.sh llhama       serial_requeue array: LlhamaFit v1 on the CORSIKA 8 table (llhama_landscape.py)
#   bash scripts/paper3/landscape.sh noise        gpu_test: noise_landscape.py, one job of 4 GPUs per start (table, 3 fresh shower sets)
#   bash scripts/paper3/landscape.sh llhama_noise serial_requeue array: the same with Poisson counts and background
W=/n/home05/zdimitrov/tambo/TambOpt; cd $W
T=/n/holylfs05/LABS/arguelles_delgado_lab/Everyone/zdimitrov/tmp_rings
D=$T/run22/landscape; mkdir -p $D/log
S=scripts/paper3/landscape.sh
if [ "$1" = run ]; then
    shift
    source slurm/env.sh; source slurm/gpu_gate.sh; [ -n "$CPU" ] || gpu_health_gate
    export MPLCONFIGDIR=/tmp/mplcache_$USER PYTHONDONTWRITEBYTECODE=1 TAMBOPT_TIME_MODEL=mean TAMBOPT_TIME_NOISE=0
    export TAMBOPT_UTILITY=swgo_trigger TAMBOPT_TWO_TIER_LAMBDA=0 TAMBOPT_TRIG_K=3 TAMBOPT_TRIG_KSTEP=2.5 TAMBOPT_TRIG_MU0=1 TAMBOPT_TRIG_SLOPE=10 TAMBOPT_TRIG_AREA=2 TAMBOPT_TRIG_MODE=step TAMBOPT_TRIG_THETA=0.25 TAMBOPT_TRIG_WIDTH=0.1 TAMBOPT_TRIG_QREF=5
    export TAMBOPT_KERNEL_NEAREST=1 TAMBOPT_KERNEL_NEAREST_W1=1 TAMBOPT_KERNEL_NEAREST_SOFT=5 GC_MODEL=$T/symscore/sig/RV/t5_hits_counts GC_START=$T/c8ft/ft20_nearest
    source slurm/run21sym_guard.sh || exit 1
    cmd=()
    for a in "$@" ,; do
        if [ "$a" = , ]; then python -u scripts/paper3/${PY:-landscape.py} "${cmd[@]}" || exit 1; cmd=(); else cmd+=("$a"); fi
    done
    exit 0
fi
SB="sbatch --parsable --chdir=$W -c 8 --mem=64g --gres=gpu:1 --mail-type=NONE -o $D/log/%x_%j.out"
if [ "$1" = smoke ]; then
    $SB -p gpu_test -t 01:30:00 -J ls_smoke $S run positions , cache sym --blocks 0:5 , cache c8 --blocks 0:5 , gate sym , gate c8
elif [ "$1" = llhama ]; then
    N=39
    CPU=1 PY=llhama_landscape.py TAMBOPT_ANA_MODEL=llhama OMP_NUM_THREADS=4 sbatch --parsable --chdir=$W -p serial_requeue -c 4 --mem=8g -t 00:40:00 \
        --requeue --open-mode=append --mail-type=NONE -J ls_llhama --array=0-$((N - 1)) -o $D/log/%x_%A_%a.out --wrap="bash $S run fit \$SLURM_ARRAY_TASK_ID/$N"
elif [ "$1" = llhama_noise ]; then
    N=123
    CPU=1 PY=llhama_landscape.py TAMBOPT_ANA_MODEL=llhama OMP_NUM_THREADS=4 sbatch --parsable --chdir=$W -p serial_requeue -c 4 --mem=8g -t 01:00:00 \
        --requeue --open-mode=append --mail-type=NONE -J ls_llnoise --array=${ARRAY:-0-$((N - 1))} -o $D/log/%x_%A_%a.out --wrap="bash $S run nfit \$SLURM_ARRAY_TASK_ID/$N"
elif [ "$1" = noise ]; then
    for s in ugrid center; do
        PY=noise_landscape.py sbatch --parsable --chdir=$W -p gpu_test -c 32 --mem=240g --gres=gpu:4 -t 00:45:00 --mail-type=NONE -J ls_noise_$s -o $D/log/%x_%j.out \
            --wrap="IFS=, read -ra G <<< \"\$CUDA_VISIBLE_DEVICES\"; i=0; p=(); for a in 'table $s' 'fresh $s 0' 'fresh $s 1' 'fresh $s 2'; do CUDA_VISIBLE_DEVICES=\${G[\$i]} bash $S run \$a > $D/log/noise_\${a// /_}.out 2>&1 & p+=(\$!); i=\$((i+1)); done; r=0; for q in \${p[@]}; do wait \$q || r=1; done; exit \$r"
        sleep 1
    done
elif [ "$1" = full ]; then
    RQ="$SB -p gpu_requeue -t 06:00:00 --requeue --open-mode=append"; C="--constraint=a100|h100|h200"
    J=""
    for i in 0 1 2 3; do J=$J:$($RQ "$C" -J ls_sym$i $S run cache sym --part $i/4); sleep 1; done
    for i in 0 1; do J=$J:$($RQ "$C" -J ls_c8$i $S run cache c8 --part $i/2); sleep 1; done
    E=""
    for s in ugrid center; do E=$E:$($RQ "$C" -d afterok$J -J ls_eval_$s $S run eval $s); sleep 1; done
    echo "tables$J tests$E"
    sbatch --parsable -p serial_requeue -t 00:10:00 --mem=100m -J landscape_ended --mail-type=END -d afterany$E --wrap="echo done" -o /dev/null
fi
