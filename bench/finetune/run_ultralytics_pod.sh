#!/usr/bin/env bash
# Ultralytics fine-tuning matrix on a plain PyTorch GPU pod: install deps, fetch data, run passes, pack results.tgz.
# Usage: bash run_ultralytics_pod.sh [OUT_DIR]   (env: PASSES, ORDER, EPOCHS, DATASETS, WEIGHTS, ULTRALYTICS_VERSION, WORKERS, LABEL, SERVE_PORT)
# Self-contained with datasets.py, scorer.py, common.py, run_ultralytics.py next to this script.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
OUT="${1:-/workspace/finetune}"
mkdir -p "$OUT"
exec > >(tee -a "$OUT/log.txt") 2>&1
echo "start $(date -u +%FT%TZ)"
if [ -n "${SERVE_PORT:-}" ]; then
    (cd "$OUT" && python3 -m http.server "$SERVE_PORT" > /dev/null 2>&1) &
fi

python3 -m pip install -q "ultralytics==${ULTRALYTICS_VERSION:-8.4.198}" pycocotools requests
python3 -m pip uninstall -y -q opencv-python || true
python3 -m pip install -q opencv-python-headless
python3 -m pip freeze > "$OUT/pip-freeze.txt"
python3 -c "import torch, ultralytics; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'ultralytics', ultralytics.__version__)"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader | tee "$OUT/gpu.txt"
GPU="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"

python3 "$HERE/datasets.py" fetch --root "$OUT/data" ${DATASETS:+--only "$DATASETS"}
for pass in ${PASSES:-0,1,2:1}; do
    echo "pass seeds ${pass%%:*}, ${pass##*:} at a time: $(date -u +%FT%TZ)"
    python3 "$HERE/run_ultralytics.py" \
        --data-root "$OUT/data" --work-dir "$OUT/work" --results "$OUT/results" \
        --weights "$OUT/weights/${WEIGHTS:-yolo26n.pt}" --download-weights --device 0 \
        --seeds "${pass%%:*}" --jobs "${pass##*:}" --order "${ORDER:-seed}" --epochs "${EPOCHS:-100}" \
        ${DATASETS:+--datasets "$DATASETS"} ${WORKERS:+--workers "$WORKERS"} --compute-label "${LABEL:-pod $GPU}" \
        || echo "some runs failed (see above)"
done
tar czf "$OUT/results.tgz" -C "$OUT" results log.txt pip-freeze.txt gpu.txt work/logs
echo "done $(date -u +%FT%TZ): $OUT/results.tgz"
touch "$OUT/DONE"
if [ -n "${SERVE_PORT:-}" ]; then
    wait
fi
