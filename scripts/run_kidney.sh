#!/usr/bin/env bash
# Train and compare the registration setups on the TRUSTED kidney CT (moving) -> US (fixed) data.
#   bash scripts/run_kidney.sh [python] [data_dir] [epochs] [names...]
# Every run uses the same preprocessing, validation split (seed 0) and loss weights; the GradICON
# runs add lambda * GradICON (uniGradICON: lambda = 1.5) and train both directions.
set -u
PY=${1:-python}
DATA=${2:-C:/Users/gabridal/Documents/TRUSTED_dataset/multireg_monai_kidney_aicp_train_test_256}
EPOCHS=${3:-100}
shift 3 2>/dev/null || true
NAMES=${@:-clipreg clipreg-gradicon promanet promanet-gradicon promanet-self}
COMMON="--data-dir $DATA --spatial resample --img-size 128 --moving-window -160 240 --epochs $EPOCHS --val-every 5 --use-checkpoint --num-workers 4"
for name in $NAMES; do
  # suffixes: -contrareg adds ContraReg (weight 0.5, needs runs/contrareg_ae), -gradicon adds GradICON (lambda 1.5)
  model=$name; extra=""
  case $model in *-gradicon) model=${model%-gradicon}; extra="$extra --gradicon-weight 1.5" ;; esac
  case $model in *-contrareg) model=${model%-contrareg}; extra="$extra --contrareg-weight 0.5" ;; esac
  out=runs/kidney/$name
  mkdir -p $out
  if [ -f $out/done ]; then echo "skip $name"; continue; fi
  resume=""; [ -f $out/last.pt ] && resume="--resume $out/last.pt"
  echo "=== $name ($(date))"
  $PY -u train.py $COMMON --model $model $extra --out-dir $out $resume > $out/stdout.txt 2>&1 && touch $out/done
  tail -n 2 $out/stdout.txt
done
