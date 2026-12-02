#!/usr/bin/env bash
set -e
OPTIMIZER=$1
SEED_START=${2:-0}
SEED_END=${3:-9}
DATA_BIN="./data-bin/iwslt14.tokenized.de-en"
PLUGIN_DIR="$HOME/fairseq_plugins"
OUTDIR="./runs/${OPTIMIZER}"
mkdir -p "$OUTDIR"
if [ "$OPTIMIZER" == "adam" ]; then
    OPT_ARGS=(--optimizer adam --adam-betas "(0.9,0.98)" --lr 0.01)
elif [ "$OPTIMIZER" == "dadapt_adam" ]; then
    OPT_ARGS=(--user-dir "$PLUGIN_DIR" --optimizer dadapt_adam --dadapt-betas "(0.9,0.98)" --dadapt-decouple --lr 1.0)
else
    echo "OPTIMIZER deve ser 'adam' ou 'dadapt_adam', foi dado: $OPTIMIZER"
    exit 1
fi
for SEED in $(seq "$SEED_START" "$SEED_END"); do
    SAVE_DIR="${OUTDIR}/seed${SEED}"
    mkdir -p "$SAVE_DIR"
    echo "=== ${OPTIMIZER}, seed ${SEED} -- salvando em ${SAVE_DIR} ==="
    fairseq-train "$DATA_BIN" \
        --arch lstm_wiseman_iwslt_de_en \
        --share-decoder-input-output-embed \
        --max-epoch 55 \
        --max-tokens 4096 \
        --update-freq 1 \
        --dropout 0.3 \
        --label-smoothing 0.1 \
        --criterion label_smoothed_cross_entropy \
        --weight-decay 0.05 \
        --lr-scheduler inverse_sqrt \
        --warmup-updates 4000 \
        --fp16 \
        --seed "$SEED" \
        --save-dir "$SAVE_DIR" \
        --log-format json \
        --log-file "${SAVE_DIR}/train.log.json" \
        "${OPT_ARGS[@]}"
done
