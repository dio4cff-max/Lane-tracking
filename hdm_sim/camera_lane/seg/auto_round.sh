#!/bin/bash
# Labelling round: wait for >= N new hand-corrected frames of CLIP's train split (no save for 60 s),
# then retrain (mixed labels, yours x6), rebuild the pre-labels of the frames not yet corrected and
# compare with the previous model on the corrected test frames. Gives up after 3 h.
#     auto_round.sh [CLIP=IMG_0606] [N=5] [OUT=seg_cnn_round2] [PREV=seg_cnn_mix19]
CLIP=${1:-IMG_0606}; N=${2:-5}; OUT=${3:-seg_cnn_round2}; PREV=${4:-seg_cnn_mix19}
S="$(cd "$(dirname "$0")" && pwd)"
D="$S/../../../data/seg_dataset"
R="$S/../../runs"
count() { python3 -c "
import json,os,sys; D=sys.argv[1]
print(sum(1 for e in json.load(open(D+'/index.json')) if e['clip']==sys.argv[2] and e['split']=='train' and os.path.exists(D+'/labels/'+e['stem']+'.png')))" "$D" "$CLIP"; }
base=$(count); end=$((SECONDS + 10800))
echo "start: $base $CLIP train labels, waiting for $N more"
while [ $SECONDS -lt $end ]; do
  n=$(count)
  last=$(stat -c %Y "$D"/labels/*.png | sort -n | tail -1)
  if [ $((n - base)) -ge $N ] && [ $(( $(date +%s) - last )) -ge 60 ]; then
    echo "got $((n - base)) new $CLIP labels ($(ls "$D/labels" | wc -l) total); training $OUT"
    cd "$S"
    ../../../.venv_cnn/bin/python train.py --labels mixed --repeat-corrected 6 --epochs 150 --out "$R/$OUT" > "$R/$OUT.log" 2>&1 || { tail -5 "$R/$OUT.log"; exit 1; }
    python3 make_prelabels_v2.py "$R/$OUT/seg_model.bin"
    ../../../.venv_cnn/bin/python evaluate.py "$R/$PREV/seg_model.bin" "$R/$OUT/seg_model.bin" --out "$R/seg_eval_$OUT" | tail -5
    exit 0
  fi
  sleep 20
done
echo "timed out waiting for labels"; exit 2
