#!/bin/bash
set -euo pipefail
lab=$(cd "$(dirname "$0")" && pwd)
here=$(cd "$lab/../../qwen4-rdna-p0" && pwd)
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$(dirname "$lab")"
export VARIANT=norm KV_DTYPE="${KV_DTYPE:-octave_k3v3_compact}" ROUNDS="${ROUNDS:-2}"
case "$2" in
    stock|selector) ;;
    *) echo "Usage: ./serve.sh TAG stock|selector" >&2; exit 2;;
esac
cd "$here/../vllm-rdna3-nvfp4"
model=$HOME/.cache/huggingface/hub/models--nvidia--Qwen4-35B-A3B-NVFP4/snapshots/00b1f612ea8c24739c2fc38d010d92ce54349e22
export HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1 PYTHONUNBUFFERED=1
out=$lab/runs/$1
source "$here/select_code.sh"
port=${PORT:-18479}
server=(pixi run --locked --executable -- vllm serve "$model" --served-model-name nvidia/Qwen4-35B-A3B-NVFP4 --host 127.0.0.1 --port "$port" --quantization modelopt --dtype bfloat16 --trust-remote-code --language-model-only --max-model-len 24576 --max-num-seqs 8 --max-num-batched-tokens 8192 --enable-prefix-caching --kv-cache-dtype "${KV_DTYPE:-fp8}" --kv-cache-memory-bytes 4294967296 --gpu-memory-utilization 0.95 --reasoning-parser qwen4 --moe-backend flydsl --seed 42 --cudagraph-metrics)
echo "$2" > "$out/mode"
if [[ "$2" == selector ]]; then
    server+=(--worker-extension-cls integration.RDNAWorker)
    if [[ ${RDNA_OVERLAY:-0} == 1 ]];then
        overlay=$("$lab/overlay.sh")
        export PYTHONPATH="$overlay:$PYTHONPATH"
        cp "$lab"/../integration/{gdn,qsa}.patch "$out/"
        if [[ ${RDNA_HC:-0} == 1 ]];then
            cp "$lab"/../integration/hc.patch "$out/"
        fi
        pixi run --locked --executable -- python -c '
import importlib.util,pathlib,sys
p=pathlib.Path(importlib.util.find_spec("vllm").origin).parent
print(p)
assert p.resolve()==pathlib.Path(sys.argv[1],"vllm").resolve()
' "$overlay" > "$out/python_source.txt"
    fi
    (cd "$lab" && sha256sum rdna_linear/*routes.json) > "$out/routes.sha256"
    (cd "$lab/.." && sha256sum integration/{__init__,gdn,hc}.py hc_gated/{wmma,dot,plans}.py lab*/rdna_linear/*.py) > "$out/worker.sha256"
fi
if test -n "${COMPILATION_CONFIG:-}"; then
    server+=(--compilation-config "$COMPILATION_CONFIG")
fi
printf '%q ' "${server[@]}" > "$out/cmd.txt"
if ss -H -ltn "( sport = :$port )" |grep -q .; then echo "Port in use"; exit 1; fi
setsid "${server[@]}" > "$out/server.log" 2>&1 &
pid=$!
stop() {
    if kill -0 "$pid" 2>/dev/null; then
        kill -TERM -- -"$pid" 2>/dev/null || true
        for _ in {1..45}; do kill -0 -- -"$pid" 2>/dev/null || break; sleep 1; done
        kill -KILL -- -"$pid" 2>/dev/null || true
    fi
    wait "$pid" 2>/dev/null || true
}
trap stop EXIT
trap 'exit 130' INT TERM
until curl --max-time 2 -fsS "http://127.0.0.1:$port/health" >/dev/null 2>&1; do
    if ! kill -0 "$pid" 2>/dev/null || ((SECONDS>900)); then tail -40 "$out/server.log"; exit 1; fi
    sleep 2
done
.venv/bin/python -u "$here/client.py" "$out" "$port" |tee "$out/client.log"
