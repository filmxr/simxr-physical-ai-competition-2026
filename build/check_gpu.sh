#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
engine=(docker)
if [[ ${DOCKER_SUDO:-0} == 1 ]]; then engine=(sudo -n docker); fi
id=$("${engine[@]}" run -d --pull=never --network none --gpus all --cap-drop ALL \
    --security-opt no-new-privileges -e AUTH_TOKEN=local-preflight \
    -e FLUX_MAX_VRAM_FRACTION=0.48 "${1:-sim-xr-rc10}")
trap '"${engine[@]}" rm -f "$id" >/dev/null' EXIT
"${engine[@]}" exec -i -e PYTHONPATH=/opt/astra-lab/vendor:/opt/positronic-vendors \
    "$id" /opt/flux-action/.venv/bin/python - <offline_check.py || {
    "${engine[@]}" logs --tail 40 "$id" >&2
    exit 1
}
if [[ ${2:-} == --score ]]; then
    "${engine[@]}" cp score_candle.py "$id:/tmp/score_candle.py"
    POLICY_ID=$id "${MOLMO_PYTHON:?Set MOLMO_PYTHON to the simulator Python}" score_candle.py
fi
