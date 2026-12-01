#!/bin/bash
# jobs/compare-pipelines.sbatch — rule-based vs LLM signed graphs, end to end.
#
#   1. starts the vLLM server (GPU, in the container, background)
#   2. while the model loads: builds + analyses the rule-based graphs (CPU)
#   3. waits until the server answers, stopping early if it dies
#   4. runs the LLM extraction over the whole corpus
#   5. stops the server, builds the LLM actor-actor graphs, compares them
#
# Everything lands in $OUT (see the settings). Submit from anywhere:
#   sbatch ~/ENB_Pipeline/jobs/compare-pipelines.sbatch
# Override settings without editing, e.g. another model:
#   sbatch --export=ALL,MODEL_DIR=Qwen3-32B,SERVED_NAME=Qwen/Qwen3-32B,CONFIG_NAME=qwen3-32b \
#          ~/ENB_Pipeline/jobs/compare-pipelines.sbatch
#
# One-time setup (see README / the session notes):
#   ~/configs/dev_config.json   the rule-based run's frozen config (result_graphs/dev_config.json)
#   ~/configs/llm_models.yaml   entry $CONFIG_NAME with base_url http://127.0.0.1:8000/v1
#   ~/data/enb-cops/            the COP PDFs (no 2024 daily)
#   ~/jobs/logs/                must exist (mkdir -p ~/jobs/logs)
#
#SBATCH --job-name=compare-pipelines
#SBATCH --nodes=1
#SBATCH --gpus=a100_7g.80gb:1
#SBATCH --qos=normal
#SBATCH --time=08:00:00
#SBATCH --output=/home/%u/jobs/logs/%x-%j.out
#SBATCH --error=/home/%u/jobs/logs/%x-%j.err

# ---- settings (each can be overridden with sbatch --export) -----------------
ME=$HOME
REPO=${REPO:-$ME/ENB_Pipeline}
IMAGE=${IMAGE:-$ME/images/vllm-v0.32.0.sqsh}
MODEL_DIR=${MODEL_DIR:-Qwen3.8-27B}            # folder under ~/llms
SERVED_NAME=${SERVED_NAME:-Qwen/Qwen3.8-27B}   # must equal served_model in the YAML
CONFIG_NAME=${CONFIG_NAME:-qwen3.8-27b}        # entry name in llm_models.yaml
MODELS_CONFIG=${MODELS_CONFIG:-$ME/configs/llm_models.yaml}
DEV_CONFIG=${DEV_CONFIG:-$ME/configs/dev_config.json}
CORPUS=${CORPUS:-$ME/data/enb-cops}
MAX_TOKENS=${MAX_TOKENS:-8192}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-16384}
WAIT_MINUTES=${WAIT_MINUTES:-60}               # give up if the server is not up by then
OUT=${OUT:-$REPO/runs/compare-${CONFIG_NAME}-$(date +%Y%m%d-%H%M)}
# ------------------------------------------------------------------------------

set -euo pipefail
echo "node: $(hostname)  model: $SERVED_NAME  out: $OUT"
for f in "$IMAGE" "$MODELS_CONFIG" "$DEV_CONFIG" "$ME/llms/$MODEL_DIR/config.json"; do
    [ -e "$f" ] || { echo "missing: $f"; exit 1; }
done
mkdir -p "$OUT"

# 1. model server ---------------------------------------------------------------
srun --container-image="$IMAGE" \
     --container-mounts="$ME/llms:/models" \
     --container-mount-home \
     --export=ALL,HF_HUB_OFFLINE=1 \
     vllm serve "/models/$MODEL_DIR" --served-model-name "$SERVED_NAME" \
        --host 127.0.0.1 --port 8000 \
        --max-model-len "$MAX_MODEL_LEN" --gpu-memory-utilization 0.90 \
     > "$OUT/vllm-server.log" 2>&1 &
SERVER=$!

stop_server() {
    kill "$SERVER" 2>/dev/null || return 0
    for _ in $(seq 30); do kill -0 "$SERVER" 2>/dev/null || return 0; sleep 1; done
    kill -9 "$SERVER" 2>/dev/null || true
}
trap stop_server EXIT

source "$ME/venvs/enbgraph/bin/activate"
cd "$REPO"
echo "git commit: $(git rev-parse --short HEAD)"

# 2. rule-based graphs, while the model loads (CPU only) -------------------------
echo "[$(date +%T)] rule-based graphs"
python -m tools.phase2_build build --corpus "$CORPUS" --config "$DEV_CONFIG" --out "$OUT/rule_graphs"
python -m tools.phase2_build analyze --out "$OUT/rule_graphs"
cp "$DEV_CONFIG" "$OUT/rule_graphs/dev_config.json"      # lets make_plots run on it
# the years the rule-based graphs cover (the config's test years)
YEARS=$(python -c "import json,sys; print(*sorted(set(json.load(open(sys.argv[1]))['test_years'])))" "$DEV_CONFIG")
echo "rule-based years: $YEARS"

# 3. wait for the server, failing fast if it dies --------------------------------
echo "[$(date +%T)] waiting for the model server"
for i in $(seq $((WAIT_MINUTES * 6))); do
    python -c "import urllib.request as u; u.urlopen('http://127.0.0.1:8000/health', timeout=5)" \
        2>/dev/null && break
    kill -0 "$SERVER" 2>/dev/null || { echo "vLLM server died, see $OUT/vllm-server.log"; exit 1; }
    [ "$i" -eq $((WAIT_MINUTES * 6)) ] && { echo "server not ready after $WAIT_MINUTES min"; exit 1; }
    sleep 10
done
echo "[$(date +%T)] server ready"

# 4. LLM extraction ---------------------------------------------------------------
python -m tools.llm_extract --corpus "$CORPUS" --out "$OUT/llm_run" \
    --model "$CONFIG_NAME" --models-config "$MODELS_CONFIG" \
    --max-tokens "$MAX_TOKENS" --no-wait
echo "[$(date +%T)] extraction done"
stop_server                                               # free the GPU for others

# 5. LLM graphs + comparison (CPU) -------------------------------------------------
# same years as the rule-based graphs, so the pooled numbers are like for like
python -m tools.llm_graphs build --triplets "$OUT/llm_run/triplets.jsonl" \
    --config "$DEV_CONFIG" --out "$OUT/llm_graphs" --years $YEARS
# every year the corpus has (e.g. 2007), for the LLM-only view
python -m tools.llm_graphs build --triplets "$OUT/llm_run/triplets.jsonl" \
    --config "$DEV_CONFIG" --out "$OUT/llm_graphs_all"
python -m tools.llm_graphs compare --rule "$OUT/rule_graphs" --llm "$OUT/llm_graphs" \
    --out "$OUT/compare"
echo "[$(date +%T)] done -> $OUT/compare/compare.md"
