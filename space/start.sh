#!/bin/sh
# Starts the model server in the background and the app in front. The app shows "not connected"
# until the model has downloaded (about 5.6 GB) and loaded, then turns green.
set -e
: "${MODEL_REPO:?set the MODEL_REPO variable in the Space settings}"
export LLM_API_KEY="$(head -c 24 /dev/urandom | od -An -tx1 | tr -d ' \n')"

/app/llama-server -hf "${MODEL_REPO}:${MODEL_QUANT:-Q4_K_M}" --no-mmproj \
  --alias pal-story --host 127.0.0.1 --port 8080 --api-key "$LLM_API_KEY" \
  --jinja --reasoning-budget 0 --threads "${THREADS:-2}" \
  --ctx-size "${CTX_SIZE:-16384}" --parallel 2 --kv-unified \
  --cache-type-k q8_0 --cache-type-v q8_0 --ctx-checkpoints 32 --checkpoint-min-step 256 \
  --cache-ram "${CACHE_RAM_MB:-2048}" &

exec streamlit run app.py --server.address=0.0.0.0 --server.port=7860 --server.headless=true
