#!/bin/sh
BUILD=$1
NN=$BUILD/nn
DATAGEN=$BUILD/datagen
TMP=$BUILD/cli_tmp
mkdir -p "$TMP"
failures=0

check() {
    if ! eval "$2" >/dev/null 2>&1; then
        echo "cli_test: FAILED: $1" >&2
        failures=$((failures + 1))
    fi
}

for d in xor linear moons circles regression spiral; do
    check "datagen $d runs" "$DATAGEN $d $TMP/$d-a.csv --n 300 --seed 7"
    check "datagen $d is reproducible" "$DATAGEN $d $TMP/$d-b.csv --n 300 --seed 7 && cmp $TMP/$d-a.csv $TMP/$d-b.csv"
    check "datagen $d seed matters" "$DATAGEN $d $TMP/$d-c.csv --n 300 --seed 8 && ! cmp -s $TMP/$d-a.csv $TMP/$d-c.csv"
    check "datagen $d writes 301 lines" "test \$(wc -l < $TMP/$d-a.csv) -eq 301"
done

check "datagen rejects unknown dataset" "! $DATAGEN nope $TMP/x.csv"
check "datagen rejects bad --n" "! $DATAGEN xor $TMP/x.csv --n -5"
check "datagen rejects odd arguments" "! $DATAGEN xor $TMP/x.csv --n"

check "nn trains on moons" "$NN train --data $TMP/moons-a.csv --loss bce --epochs 5"
check "nn trains regression without validation" "$NN train --data $TMP/regression-a.csv --loss mse --val 0 --epochs 5"
check "nn trains spiral with softmax" "$NN train --data $TMP/spiral-a.csv --loss cce --hidden 8,8 --act relu --epochs 5"
check "nn writes history and grid" "$NN train --data $TMP/moons-a.csv --loss bce --epochs 3 --history $TMP/h.csv --grid $TMP/g.csv && test \$(wc -l < $TMP/h.csv) -eq 4 && test \$(wc -l < $TMP/g.csv) -eq 22501"
check "nn runs are reproducible" "$NN train --data $TMP/moons-a.csv --loss bce --epochs 20 > $TMP/r1.txt && $NN train --data $TMP/moons-a.csv --loss bce --epochs 20 > $TMP/r2.txt && diff -I '^Trained' $TMP/r1.txt $TMP/r2.txt"

check "nn rejects missing --loss" "! $NN train --data $TMP/moons-a.csv"
check "nn rejects unknown loss" "! $NN train --data $TMP/moons-a.csv --loss hinge"
check "nn rejects softmax on a single output" "! $NN train --data $TMP/regression-a.csv --loss cce --epochs 1"
check "nn rejects negative epochs" "! $NN train --data $TMP/moons-a.csv --loss bce --epochs -1"
check "nn rejects zero batch" "! $NN train --data $TMP/moons-a.csv --loss bce --batch 0"
check "nn rejects bad hidden list" "! $NN train --data $TMP/moons-a.csv --loss bce --hidden 4,,4"
check "nn rejects val of 1" "! $NN train --data $TMP/moons-a.csv --loss bce --val 1"
check "nn rejects missing file" "! $NN train --data $TMP/nope.csv --loss bce"
check "nn rejects momentum of 1" "! $NN train --data $TMP/moons-a.csv --loss bce --momentum 1"
check "nn rejects negative l2" "! $NN train --data $TMP/moons-a.csv --loss bce --l2 -0.1"

$NN train --data "$TMP/moons-a.csv" --loss bce --hidden 8 --epochs 30 --val 0 --momentum 0.9 \
    --l2 0.0001 --print-every 30 --save "$TMP/model.txt" > "$TMP/train.txt" 2>&1
train_loss=$(grep '^Epoch' "$TMP/train.txt" | tail -1 | sed 's/.*Loss: \([0-9.]*\).*/\1/')
check "nn saves a model" "test -s $TMP/model.txt"
check "predict reproduces the final training loss" "$NN predict --model $TMP/model.txt --data $TMP/moons-a.csv | grep -q 'Loss (bce): $train_loss'"
check "predict writes one row per sample" "$NN predict --model $TMP/model.txt --data $TMP/moons-a.csv --out $TMP/p.csv && test \$(wc -l < $TMP/p.csv) -eq 301"
check "predict rejects data of the wrong shape" "! $NN predict --model $TMP/model.txt --data $TMP/spiral-a.csv"
check "predict rejects a missing model" "! $NN predict --model $TMP/nope.txt --data $TMP/moons-a.csv"
head -c 100 "$TMP/model.txt" > "$TMP/cut.txt"
check "predict rejects a truncated model" "! $NN predict --model $TMP/cut.txt --data $TMP/moons-a.csv"
check "predict needs --model" "! $NN predict --data $TMP/moons-a.csv"

printf 'x0,y0\n1,2\noops\n' > "$TMP/bad.csv"
check "nn reports malformed line" "$NN train --data $TMP/bad.csv --loss mse 2>&1 | grep -q 'bad.csv:3'"

rm -rf "$TMP"
if [ "$failures" -eq 0 ]; then
    echo "PASS cli"
else
    echo "FAIL cli ($failures failed checks)"
    exit 1
fi
